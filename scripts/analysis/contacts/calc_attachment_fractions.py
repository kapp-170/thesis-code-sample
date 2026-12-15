"""Summarize saved membrane-contact states as per-replica attachment fractions and equal-
weight replica means with sample standard deviations. Write per-system and batch
comparison CSVs."""

import numpy as np
import pandas as pd

from contact_summary_helpers import parser, discover, load, labels, comparison_destination, finish
from analysis_helpers import write_csv


# Mean calculation and statistics
def attachment_rows(data, replicas):
    """Return per-replica fractions and an equally weighted mean (sample SD, ddof=1)."""
    # Read observed attachment states and count frames within each replica.
    rows = []
    for replica in replicas:
        values = data[replica].dropna().to_numpy(dtype=float)
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f'{replica}: attachment must be 0, 1 or blank')
        rows.append(dict(replica=replica, n_frames=len(values), attached_frames=int(values.sum())))
    for row in rows:
        n = row['n_frames']
        row['attachment_fraction'] = row['attached_frames'] / n if n else np.nan
        row['attachment_fraction_stddev'] = np.nan
    # Calculate the equal-weight replica mean and between-replica spread.
    fractions = [r['attachment_fraction'] for r in rows if r['n_frames']]
    rows.append(dict(replica='mean', n_frames=sum(r['n_frames'] for r in rows),
                     attached_frames=sum(r['attached_frames'] for r in rows),
                     n_replicas=len(fractions),
                     attachment_fraction=np.mean(fractions) if fractions else np.nan,
                     attachment_fraction_stddev=np.std(fractions, ddof=1) if len(fractions) > 1 else np.nan))
    return rows


# Workflow and output
def run(args):
    """Write system details and replica mean/SD comparisons for each membrane."""
    systems, roots = discover(args, 'membrane_contact.csv')
    combined, sources, metas = [], [], []
    for system in systems:
        meta, data, replicas, source = load(system, 'membrane_contact.csv')
        rows = [{**labels(system, meta), **r} for r in attachment_rows(data, replicas)]
        info = {'aggregation': 'Equal weight per nonempty replica; blanks excluded; counts are totals',
                'stddev': 'Sample standard deviation across replica fractions (ddof=1); blank for fewer than 2 replicas',
                'sources': [source]}
        write_csv(system / 'contacts/table_summaries/attachment_fractions.csv', info, pd.DataFrame(rows))
        combined.extend(rows)
        sources.append(source)
        metas.append(meta.get('resolution'))

    # comparison csv
    if not args.input_dir:
        resolution = metas[0] if len(set(metas)) == 1 else None
        output_dir = comparison_destination(args, roots, systems, resolution)
        means = pd.DataFrame(combined).query("replica == 'mean'")

        for membrane, suffix in [('plasma_membrane', 'pm'), ('synaptic_vesicle', 'sv')]:
            subset = means.loc[means.membrane == membrane]

            # pivot rejects duplicate peptide/resolution entries rather than averaging them.
            summary = subset.pivot(index='protein', columns='resolution',
                                   values='attachment_fraction').reindex(columns=['AA', 'CG'])
            stddev = subset.pivot(index='protein', columns='resolution',
                                  values='attachment_fraction_stddev').reindex(columns=['AA', 'CG'])
            summary = summary.join(stddev.add_suffix('_stddev'))
            summary = summary.rename_axis('peptide').reset_index()
            membrane_sources = [source for row, source in zip(
                means.to_dict('records'), sources) if row['membrane'] == membrane]
            write_csv(output_dir / 'table_summaries' / f'attachment_fractions_{suffix}.csv',
                      {**info, 'sources': membrane_sources, 'membrane': membrane}, summary,
                      float_format='%.2f')


if __name__ == '__main__':
    finish(parser(__doc__), run)
