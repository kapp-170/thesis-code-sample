"""Extract atomistic interaction counts from saved event CSVs and summarize replica mean
counts. Write compact count CSVs and batch comparison tables."""

import pandas as pd

from contact_summary_helpers import parser, discover, comparison_destination, finish
from contact_occupancy import MEMBRANE_SUFFIXES
from interaction_counts import EVENT_FILES, COUNT_FILES, convert_events, load_counts, summary
from analysis_helpers import write_csv


# Workflow and output
def run(args):
    """Convert or reuse event counts and write membrane-specific replica-mean comparison tables."""
    if args.cg_dir:
        raise ValueError('Interaction counts are AA-only')
    for kind in args.analyses:
        systems, roots = discover(args, EVENT_FILES[kind])
        rows, sources = [], []
        for system in systems:
            if args.refresh or not (system / 'contacts' / COUNT_FILES[kind]).exists():
                convert_events(system, kind)
            meta, data, replicas = load_counts(system, kind)
            protein, membrane = meta['system_names']
            rows.append(dict(protein=protein, membrane=membrane, **summary(data, replicas)))
            sources.append(dict(system=meta['system_names'], source_metadata=meta))
        if not args.input_dir:
            destination = comparison_destination(args, roots, systems, 'AA') / 'table_summaries'
            table = pd.DataFrame(rows)
            for membrane, suffix in MEMBRANE_SUFFIXES.items():
                subset = table.loc[table.membrane == membrane, ['protein', 'mean_count', 'stddev_count']]
                if subset.protein.duplicated().any():
                    raise ValueError('Duplicate proteins in comparison; select one AA root')
                info = dict(interaction=kind, membrane=membrane,
                            aggregation='Equal-weight mean of unsmoothed replica means; empty lists count as zero; missing samples excluded',
                            stddev='Sample SD of replica means (ddof=1); blank with fewer than two replicas',
                            sources=[s for s in sources if s['system'][1] == membrane])
                write_csv(destination / f'{COUNT_FILES[kind][:-4]}_{suffix}.csv', info, subset)


if __name__ == '__main__':
    p = parser(__doc__)
    p.add_argument('--analyses', nargs='+', choices=list(EVENT_FILES), default=list(EVENT_FILES))
    p.add_argument('--refresh', action='store_true', help='Regenerate counts from saved event CSVs')
    finish(p, run)
