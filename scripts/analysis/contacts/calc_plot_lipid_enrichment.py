"""Calculate atomistic lipid enrichment from saved neighborhood counts using equal-weight
replica means. Write enrichment CSV summaries, replica time-series PNGs and batch
comparison heatmaps."""

# Enter upper-leaflet counts or fractions; they are normalized to sum to one.
# Use exact CSV species names (e.g. check SAPI24 versus a truncated GRO name).
LEAFLET_COMPOSITIONS = [
    ('plasma_membrane', {'POPC': 35, 'POPE': 20, 'DOPS': 15,
                         'CHL1': 25, 'SAPI': 4, 'SAPI2': 1}),
    ('synaptic_vesicle', {'POPC': 30, 'POPE': 25, 'DOPS': 15,
                         'CHL1': 25, 'SAPI': 5}),
]

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap
import numpy as np
import pandas as pd

from contact_summary_helpers import (parser, discover, load, labels, comparison_destination,
                                     finish, PRETTY_NAMES)
from analysis_helpers import write_csv, save_figure, ordered_lipids
from project_paths import PROTEINS


# Geometry and calculations
def reference_composition(membrane):
    """Normalize the configured upper-leaflet counts or fractions."""
    definitions = dict(LEAFLET_COMPOSITIONS)
    if len(definitions) != len(LEAFLET_COMPOSITIONS):
        raise ValueError('Duplicate membranes in LEAFLET_COMPOSITIONS')
    composition = definitions.get(membrane)
    if not composition or any(v is None for v in composition.values()):
        raise ValueError(f'Fill LEAFLET_COMPOSITIONS for {membrane} before running enrichment')
    values = np.asarray(list(composition.values()), dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or values.sum() <= 0:
        raise ValueError('Leaflet counts/fractions must be finite, nonnegative and have positive total')
    return {s: float(v / values.sum()) for s, v in zip(composition, values)}


SUMMARY_DEFINITION = {
    'definition': 'Within each replica: mean nonempty-frame local fraction / reference fraction',
    'aggregation': 'Equal weight per replica with a defined composition; summary replica=mean; counts are totals',
    'stdev_definition': 'For replica=mean: sample SD of replica mean enrichments (ddof=1), undefined below two replicas; per-replica SD remains temporal population SD (ddof=0)',
    'empty_neighborhoods': 'Excluded from compositions; replicas without nonempty frames excluded from mean and SD',
}


# Mean calculation and statistics
def enrichment(data, replicas, reference):
    """Return temporal replica summaries and their equal-weight mean and sample SD."""
    # Read neighborhood counts and normalize each nonempty frame.
    species = list(reference)
    baseline = np.array(list(reference.values()))
    traces, arrays, rows = {}, {}, []
    for replica in replicas:
        part = data.loc[data[replica].notna()]
        counts = []
        for cell in part[replica]:
            record = json.loads(cell)
            if not isinstance(record, dict) or set(record) != set(reference):
                raise ValueError(f'{replica}: neighborhood species must exactly match the leaflet composition')
            values = np.array([record[s] for s in species], dtype=float)
            if (not np.isfinite(values).all() or np.any(values < 0)
                    or np.any(values != np.floor(values))):
                raise ValueError('Neighborhood counts must be finite nonnegative integers')
            if np.any((baseline == 0) & (values > 0)):
                raise ValueError('Observed a lipid with zero reference abundance')
            counts.append(values)
        counts = np.asarray(counts, dtype=float).reshape(-1, len(species))
        total = counts.sum(axis=1)
        fractions = np.divide(counts, total[:, None], out=np.full_like(counts, np.nan),
                              where=total[:, None] > 0)
        ratios = np.divide(fractions, baseline, out=np.full_like(fractions, np.nan), where=baseline > 0)
        traces[replica] = (part.time_ns.to_numpy(dtype=float), ratios)
        arrays[replica] = (counts, fractions)
    # Calculate each replica's mean composition and temporal spread.
    for replica, (counts, fractions) in arrays.items():
        valid = counts.sum(axis=1) > 0
        means = fractions[valid].mean(axis=0) if valid.any() else np.full(len(species), np.nan)
        # Population spread of observed frame-wise enrichment (not replica means
        # or display-bin averages). Empty neighborhoods carry no composition.
        stdevs = fractions[valid].std(axis=0, ddof=0) if valid.any() else np.full(len(species), np.nan)
        for i, species_name in enumerate(species):
            rows.append(dict(replica=replica, lipid=species_name, n_frames=len(counts),
                             n_nonempty_frames=int(valid.sum()), n_empty_frames=int((~valid).sum()),
                             reference_fraction=baseline[i], local_fraction=means[i],
                             enrichment=means[i] / baseline[i] if baseline[i] else np.nan,
                             enrichment_stdev=stdevs[i] / baseline[i] if baseline[i] else np.nan,
                             mean_neighbor_count=float(counts[:, i].mean()) if len(counts) else np.nan))
    # Average replica means with equal weights and calculate sample SD.
    for species_name in species:
        parts = [row for row in rows if row['lipid'] == species_name]
        valid = [row for row in parts if row['n_nonempty_frames']]
        values = [row['enrichment'] for row in valid]
        rows.append(dict(
            replica='mean', lipid=species_name, n_replicas=len(valid),
            **{key: sum(row[key] for row in parts)
               for key in ('n_frames', 'n_nonempty_frames', 'n_empty_frames')},
            reference_fraction=reference[species_name],
            local_fraction=np.mean([row['local_fraction'] for row in valid]) if valid else np.nan,
            enrichment=np.mean(values) if values else np.nan,
            enrichment_stdev=np.std(values, ddof=1) if len(values) > 1 else np.nan,
            mean_neighbor_count=np.mean([row['mean_neighbor_count'] for row in parts
                                         if row['n_frames']]) if any(row['n_frames'] for row in parts) else np.nan))
    return rows, traces


def time_bins(times, values, width):
    """Average display traces in absolute-time bins, retaining empty bins as gaps."""
    if width == 0 or not len(times):
        return times, values
    indices = np.floor(times / width).astype(int)
    table = pd.DataFrame(values)
    table['bin'] = indices
    averaged = table.groupby('bin').mean().reindex(range(indices.min(), indices.max() + 1))
    return (averaged.index.to_numpy() + .5) * width, averaged.to_numpy()


# Plotting and figure formatting
def plot_traces(traces, reference, path, bin_ns):
    """Save one time-series panel per replica with shared species colors and axis scales."""
    fig, axes = plt.subplots(len(traces), 1, figsize=(12, 2.8 * len(traces)),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    colors = {s: plt.get_cmap('tab10')(i) for i, s in enumerate(sorted(reference))}
    for ax, (replica, (times, values)) in zip(axes[:, 0], traces.items()):
        x, y = time_bins(times, values, bin_ns)
        for i, species in enumerate(reference):
            ax.plot(x, y[:, i], color=colors[species], label=species, linewidth=1,
                    marker='.' if len(x) == 1 else None)
        ax.axhline(1, color='grey', linestyle='--', linewidth=.8)
        ax.set(title=f'{replica} (n={len(times)})', ylabel='Enrichment', ylim=(0, None))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(ncol=min(6, len(reference)), fontsize=9)
    axes[-1, 0].set_xlabel('Absolute trajectory time [ns]')
    save_figure(fig, path)
    plt.close(fig)


def plot_comparison(table, path, statistic='enrichment'):
    """Compare equal-weight replica means or between-replica sample SDs."""
    if statistic not in ('enrichment', 'enrichment_stdev'):
        raise ValueError(f'Unknown enrichment statistic: {statistic}')
    is_stdev = statistic == 'enrichment_stdev'
    means = table[table.replica == 'mean']
    matrix = means.pivot(index='protein', columns='lipid', values=statistic)
    matrix = matrix.reindex(columns=ordered_lipids(matrix.columns))
    order = [p for p in PROTEINS if p in matrix.index]
    matrix = matrix.reindex(order + [p for p in matrix.index if p not in order])
    finite = matrix.to_numpy()[np.isfinite(matrix.to_numpy())]
    maximum = max(2., float(finite.max())) if len(finite) else 2.
    if is_stdev:
        maximum = float(finite.max()) if len(finite) and finite.max() > 0 else 1.
    fig, ax = plt.subplots(figsize=(max(9, len(matrix.columns) * 1.4), max(3, len(matrix) * .65)),
                           layout='constrained')
    cmap = (LinearSegmentedColormap.from_list('enrichment_stdev', ['white', '#333333'])
            if is_stdev else plt.get_cmap('RdBu_r').copy())
    cmap.set_bad('#dddddd')
    norm = Normalize(vmin=0, vmax=maximum) if is_stdev else TwoSlopeNorm(vmin=0, vcenter=1, vmax=maximum)
    image = ax.imshow(matrix.to_numpy(), aspect='auto', cmap=cmap,
                      norm=norm)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix)), [PRETTY_NAMES.get(p, p) for p in matrix.index])
    for i, row in enumerate(matrix.to_numpy()):
        for j, value in enumerate(row):
            text = f'{value:.2f}' if np.isfinite(value) else '–'
            ax.text(j, i, text, ha='center', va='center',
                    color='white' if np.isfinite(value) and
                    ((value > .6 * maximum) if is_stdev else (value < .3 or value > .75 * maximum)) else 'black')
    colorbar = fig.colorbar(image, ax=ax, pad=.09, fraction=.035)
    colorbar.set_label('Replica mean enrichment SD' if is_stdev else 'Mean enrichment', labelpad=18)
    save_figure(fig, path)
    plt.close(fig)


# Workflow and output
def run(args):
    """Write AA enrichment tables, replica traces and batch protein comparisons."""
    if not np.isfinite(args.bin_ns) or args.bin_ns < 0:
        raise ValueError('--bin-ns must be finite and nonnegative')
    systems, roots = discover(args, 'lipid_neighborhood.csv')
    combined, sources, references, aa_systems = [], [], {}, []
    for system in systems:
        meta, data, replicas, source = load(system, 'lipid_neighborhood.csv')
        if meta['resolution'] != 'AA':
            if args.input_dir:
                raise ValueError('Lipid enrichment is AA-only')
            print(f'Skipping non-AA neighborhood: {system}')
            continue
        names = labels(system, meta)
        aa_systems.append(system)
        reference = reference_composition(names['membrane'])
        references[names['membrane']] = reference
        rows, traces = enrichment(data, replicas, reference)
        rows = [{**names, **row} for row in rows]
        info = {'sources': [source], 'reference_composition': reference,
                **SUMMARY_DEFINITION,
                'display_bin_ns': args.bin_ns}
        write_csv(system / 'contacts/table_summaries/lipid_enrichment.csv', info, pd.DataFrame(rows))
        plot_traces(traces, reference, system / 'contacts/plots/lipid_enrichment_vs_time.png', args.bin_ns)
        combined.extend(rows)
        sources.append(source)
    if not combined:
        raise ValueError('No AA neighborhood inputs found')
    if not args.input_dir:
        table = pd.DataFrame(combined)
        if table.duplicated(['protein', 'membrane', 'replica', 'lipid']).any():
            raise ValueError('Duplicate systems in batch roots; select one dataset per protein/membrane')
        destination = comparison_destination(args, roots, aa_systems, 'AA')
        write_csv(destination / 'table_summaries/lipid_enrichment.csv',
                  {**info, 'sources': sources, 'reference_composition': references}, table)
        for membrane, group in table.groupby('membrane'):
            plot_comparison(group, destination / 'plots' / f'lipid_enrichment_{membrane}.png')
            plot_comparison(group, destination / 'plots' / f'lipid_enrichment_stdev_{membrane}.png',
                            statistic='enrichment_stdev')


if __name__ == '__main__':
    p = parser(__doc__)
    p.add_argument('--bin-ns', type=float, default=10., help='Display-bin width; summaries always use unsmoothed frames')
    finish(p, run)
