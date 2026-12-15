"""Calculate lipid enrichment for all, straight and bent conformations using saved
neighborhoods and physical replica mappings. Write summary CSVs and conformation
comparison heatmaps."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap

from cluster_contacts_helpers import (parser as shared_parser, discover, load, check_cutoffs, finish,
                                      conformation_directory, CONFORMATIONS, LABELS)
from analysis_helpers import write_csv, save_figure, ordered_lipids
from project_paths import PRETTY_NAMES
from analysis.contacts.calc_plot_lipid_enrichment import reference_composition, enrichment, SUMMARY_DEFINITION
from filter_clusters import add_replica_arguments, replica_frame_ranges, frame_replicas


# Command-line configuration
def parser(description=__doc__):
    """Choose conformation comparisons or explicit cross-membrane panels."""
    p = shared_parser(description)
    p.add_argument('--compare', choices=['clusters'], default='clusters')
    add_replica_arguments(p)
    return p


# Selections and data preparation
def replica_streams(data, metadata, ranges=None):
    """Split saved cluster cells by physical replica using explicit frame provenance."""
    stored = metadata.get('replica_frame_ranges')
    if stored and ranges:
        keys = ('replica', 'start_frame', 'stop_frame')
        if [[r[k] for k in keys] for r in stored] != [[r[k] for k in keys] for r in ranges]:
            raise ValueError('Supplied replica ranges disagree with saved metadata')
    ranges = ranges or stored
    if not ranges:
        raise ValueError('Cluster replica identities are unavailable: supply --replica-trajectories '
                         'or --replica-frame-counts in R1, R2, ... concatenation order')
    identities = frame_replicas(data.frame.to_numpy(), ranges)
    if 'replica' in data and not np.array_equal(data.replica.to_numpy(), identities):
        raise ValueError('Saved replica column disagrees with combined-frame ranges')
    result = data[['frame', 'time_ns']].copy()
    streams = [entry['replica'] for entry in ranges]
    for replica in streams:
        result[replica] = data.cluster.where(identities == replica)
    return result, streams, ranges


# Plotting and figure formatting
def plot_comparison(table, membranes, statistic='enrichment'):
    """Return shared-scale heatmaps with General/Straight/Bent on the y axis."""
    is_stdev = statistic == 'enrichment_stdev'
    species = ordered_lipids(table.lipid.unique())
    matrices = []
    for membrane in membranes:
        part = table[table.membrane == membrane]
        matrix = part.pivot(index='conformation', columns='lipid', values=statistic)
        matrix = matrix.reindex(index=CONFORMATIONS, columns=species)
        matrices.append(matrix)
    values = np.concatenate([matrix.to_numpy().ravel() for matrix in matrices])
    finite = values[np.isfinite(values)]
    maximum = max(2., float(finite.max())) if len(finite) else 2.
    if is_stdev:
        maximum = float(finite.max()) if len(finite) and finite.max() > 0 else 1.
    if is_stdev:
        cmap = LinearSegmentedColormap.from_list('enrichment_stdev', ['white', '#333333'])
        norm = Normalize(vmin=0, vmax=maximum)
    else:
        cmap = plt.get_cmap('RdBu_r')
        norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=maximum)
    cmap = cmap.with_extremes(bad='#dddddd')
    width = max(9, len(species) * 1.4) * len(membranes)
    fig, axes = plt.subplots(1, len(membranes), figsize=(width, 3.2),
                             squeeze=False, layout='constrained')
    for ax, membrane, matrix in zip(axes[0], membranes, matrices):
        image = ax.imshow(matrix.to_numpy(), aspect='auto', cmap=cmap, norm=norm)
        ax.set_xticks(range(len(species)), species)
        ax.set_yticks(range(len(CONFORMATIONS)), [LABELS[name] for name in CONFORMATIONS])
        for row_index, row in enumerate(matrix.to_numpy()):
            for column_index, value in enumerate(row):
                label = f'{value:.2f}' if np.isfinite(value) else '–'
                dark = value > .6 * maximum if is_stdev else value < .3 or value > .75 * maximum
                color = 'white' if np.isfinite(value) and dark else 'black'
                ax.text(column_index, row_index, label, ha='center', va='center', color=color)
    description = 'Replica mean enrichment SD' if is_stdev else 'Mean enrichment'
    colorbar = fig.colorbar(image, ax=list(axes[0]), pad=.04, fraction=.035)
    colorbar.set_label(description)
    return fig


# Workflow and output
def run(args):
    """Write ordinary enrichment summaries and conformation heatmaps from saved CSVs."""
    root, systems = discover(args)
    mode = getattr(args, 'compare', 'clusters')
    if mode == 'membranes' and len(systems) != 2:
        raise ValueError('--compare membranes requires both membrane directories under --aa-dir')
    pending = []
    combined, sources, references = [], [], {}
    for system in systems:
        loaded = {}
        for name in CONFORMATIONS:
            result = load(system, name, 'lipid_neighborhood.csv')
            if result is not None:
                loaded[name] = result
        if not loaded:
            raise ValueError(f'No neighborhood CSVs found: {system}')
        check_cutoffs(list(loaded.values()), 'radius_nm')
        reference = reference_composition(system.name)
        references[system.name] = reference
        ranges = replica_frame_ranges(args, system)
        for name, (metadata, data, streams, path) in loaded.items():
            used_ranges = None
            if name != 'general':
                data, streams, used_ranges = replica_streams(data, metadata, ranges)
            rows, _ = enrichment(data, streams, reference)
            # Retain standard summary columns, adding the conformation identity.
            rows = [{'protein': root.name, 'membrane': system.name,
                     'resolution': 'AA', 'conformation': name, **row} for row in rows]
            info = {'sources': [path], 'source_metadata': metadata,
                    'reference_composition': reference,
                    **SUMMARY_DEFINITION,
                    'replica_frame_ranges': used_ranges,
                    'filtering': 'No additional time/stride filtering or display bins'}
            destination = conformation_directory(system, name) / 'contacts/table_summaries/lipid_enrichment.csv'
            pending.append((destination, info, pd.DataFrame(rows)))
            combined.extend(rows)
            sources.append(path)
    table = pd.DataFrame(combined)
    for destination, info, data in pending:
        write_csv(destination, info, data)
    if mode == 'membranes':
        comparisons = [(root / 'comparisons/contacts', table,
                        [system.name for system in systems], 'membranes')]
    else:
        comparisons = []
        for system in systems:
            part = table[table.membrane == system.name]
            destination = system / 'conformation/cluster/comparisons/contacts'
            comparisons.append((destination, part, [system.name], system.name))

    for destination, part, membranes, suffix in comparisons:
        # Limit summary provenance to the membranes shown in this comparison.
        relevant_sources = [path for path in sources
                            if any(Path(path).is_relative_to(root / membrane) for membrane in membranes)]
        info = {'sources': relevant_sources,
                'reference_composition': {name: references[name] for name in membranes},
                **SUMMARY_DEFINITION,
                'replica_frame_ranges': {str(dest): meta['replica_frame_ranges']
                                        for dest, meta, _ in pending
                                        if any(dest.is_relative_to(root / m) for m in membranes)}}
        write_csv(destination / 'table_summaries/lipid_enrichment.csv', info, part)
        means = part[part.replica == 'mean']
        for statistic in ('enrichment', 'enrichment_stdev'):
            fig = plot_comparison(means, membranes, statistic)
            stem = 'lipid_enrichment_stdev' if statistic == 'enrichment_stdev' else 'lipid_enrichment'
            try:
                save_figure(fig, destination / 'plots' / f'{stem}_{suffix}.png')
            finally:
                plt.close(fig)


if __name__ == '__main__':
    finish(parser(__doc__), run)
