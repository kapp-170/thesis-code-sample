"""Match saved orientation and local bending measurements by frame and time. Write
insertion-depth, azimuth and tilt scatter PNGs against local angles and torsion."""

# Imports
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / 'project_paths.py').is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError('Keep this script below scripts/project_paths.py')

from analysis_helpers import read_csv, replica_directories, resolve_input
from project_paths import MEMBRANES
from analysis.conformation.conformation_plotting import (
    load_angles, wrap_degrees, caption, title, finish, main,
)

QUANTITIES = {
    'insertion_depth_nm': ('insertion_depth', 'Insertion depth [nm]', 'Depth negative inward, positive outside.'),
    'azimuth_deg': ('azimuth', 'Azimuth [°]', 'Azimuth wrapped to [−180°, 180°).'),
    'tilt_deg': ('tilt', 'Tilt [°]', ''),
}
ORIENTATION = 'orientation.csv'


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input-dir', required=True, type=Path,
                   help='Analysis protein folder, e.g. wt_cpx; also accepts wt_cpx/plasma_membrane')
    p.add_argument('--local-csv', help='Local-bending CSV basename within conformation/; required when multiple CSVs exist')
    p.add_argument('--local-angle', type=int, nargs=3, action='append',
                   metavar=('I', 'J', 'K'),
                   help='Three residue numbers; repeat for additional panels. Default: 9 10 11')
    return p


# Selections and data preparation
def match_frames(angles, depth, replica):
    """Validate and join common frame IDs; return matched rows and the excluded-row count."""
    for table in (angles, depth):
        if table.empty or not np.isfinite(table[['frame', 'time_ns']]).all().all():
            raise ValueError(f'{replica}: empty data or nonfinite frame/time')
        if table.frame.duplicated().any() or (table.frame % 1 != 0).any():
            raise ValueError(f'{replica}: duplicate or noninteger frames')
        if np.any(np.diff(table.time_ns) <= 0):
            raise ValueError(f'{replica}: timestamps must increase')
    # Matched frames
    paired = angles.merge(depth[['frame', 'time_ns', *QUANTITIES]], on='frame',
                          suffixes=('', '_depth'), validate='one_to_one')
    if paired.empty or not np.allclose(paired.time_ns, paired.time_ns_depth, rtol=0, atol=1e-8):
        raise ValueError(f'{replica}: no common frames or mismatched timestamps')
    dropped = len(angles) + len(depth) - 2 * len(paired)
    return paired.drop(columns='time_ns_depth'), dropped


# Plotting and figure formatting
def padded_limits(samples):
    """Return finite-data limits with 5% padding; reject empty finite samples."""
    samples = np.asarray(samples)
    samples = samples[np.isfinite(samples)]
    if not samples.size:
        raise ValueError('No finite paired samples to plot')
    low, high = samples.min(), samples.max()
    padding = .05 * (high - low) if high > low else max(abs(low) * .05, .01)
    return low - padding, high + padding


# Data reading and input discovery
def load_system(system, local_path, local_angle=None):
    """Match angle/orientation data; return metadata, replica tables, selected columns and provenance notes."""
    metadata, angles = load_angles(local_path)
    expected = [system.parent.name, system.name]
    if metadata['system_names'] != expected or metadata.get('angle_unit', 'degree') != 'degree':
        raise ValueError(f'{local_path}: unexpected system identity or angle units')
    columns = next(iter(angles.values())).columns
    locals_ = [c for c in columns if c.startswith('angle_')]
    torsions = [c for c in columns if c.startswith('torsion_')]
    # Residue selection
    selected = ['angle_' + '_'.join(map(str, triplet)) + '_deg'
                for triplet in (local_angle or [[9, 10, 11]])]
    if any(column not in locals_ for column in selected) or len(torsions) != 1:
        raise ValueError(f'{local_path}: select a local angle from {locals_}; expected one torsion')
    directories = replica_directories(system, [ORIENTATION])
    if {p.name for p in directories} != set(angles):
        raise ValueError(f'{system}: orientation/local CSV replica sets differ')
    records, notes = {}, []
    # Replica ordering
    for replica, table in angles.items():
        source, depth = read_csv(system / replica / ORIENTATION)
        if source.get('system') != [*expected, replica]:
            raise ValueError(f'{replica}: orientation system identity does not match')
        paired, dropped = match_frames(table, depth, replica)
        records[replica] = paired
        notes.append(f'{replica}: {len(paired)} matched, {dropped} unmatched source rows; '
                     f'{paired.time_ns.min():g}–{paired.time_ns.max():g} ns; orientation {caption(source)}')
    return metadata, records, [torsions[0], *selected], notes


# Plotting and figure formatting
def plot_system(system, local_path, local_angle=None):
    """Save orientation-versus-angle figures and return their output Paths."""
    metadata, records, columns, notes = load_system(system, local_path, local_angle)
    return [plot_quantity(system, metadata, records, columns, notes.copy(), quantity)
            for quantity in QUANTITIES]


def plot_quantity(system, metadata, records, columns, notes, quantity):
    """Save one orientation-versus-angle figure and return its output Path."""
    stem, label, convention = QUANTITIES[quantity]
    colors = dict(zip(records, plt.get_cmap('tab10').colors * (1 + len(records) // 10)))
    fig, axes = plt.subplots(len(columns), 1, figsize=(11, 5 * len(columns)), layout='constrained')
    try:
        for ax, column in zip(axes, columns):
            all_x, all_y = [], []
            # Replica processing
            for replica, table in records.items():
                x = table[column].to_numpy(dtype=float)
                if column.startswith('torsion_'):
                    x = wrap_degrees(x)
                y = table[quantity].to_numpy(dtype=float)
                # Roll wrapping
                if quantity == 'membrane_roll_deg':
                    y = wrap_degrees(y)
                valid = np.isfinite(x) & np.isfinite(y)
                if not valid.any():
                    raise ValueError(f'{replica}: no finite {quantity}/{column} pairs')
                notes.append(f'{replica}/{column}: {int((~valid).sum())} undefined pairs omitted')
                # Scatter points
                ax.scatter(x[valid], y[valid], s=8, alpha=.3,
                           color=colors[replica], label=replica, edgecolors='none', rasterized=True)
                all_x.extend(x[valid])
                all_y.extend(y[valid])
            residues = '–'.join(column.split('_')[1:-1])
            kind = 'Local torsion' if column.startswith('torsion_') else 'Local angle'
            ax.set(xlabel=f'{kind} {residues} [°]', ylabel=label,
                   xlim=padded_limits(all_x), ylim=padded_limits(all_y))
            # Legend
            ax.legend(loc='best', ncol=len(records), markerscale=3)
            ax.grid(alpha=.2)
        fig.suptitle(f'{title(metadata)} — {label.split(' [')[0].lower()} against angles')
        output = system / 'conformation' / 'plots' / f'{stem}_vs_angles.png'
        note = (f'Raw matched frames; angles {caption(metadata)}. {convention} '
                'Torsion wrapped to [−180°, 180°). ' + '; '.join(notes))
        # Figure provenance
        print(note)
        finish(fig, output, f'Raw frame-matched samples; angles {caption(metadata)}. '
               f'{convention} Torsion wrapped to [−180°, 180°). '
               'See console for orientation cutoffs, time ranges and excluded-row counts.')
        return output
    finally:
        plt.close(fig)


# Workflow and output
def run(args):
    """Discover protein/membrane inputs and save orientation-versus-angle PNGs. Returns None."""
    root = resolve_input(args.input_dir)
    if not root.is_dir():
        raise ValueError(f'Missing input folder: {root}')
    if args.local_csv and Path(args.local_csv).name != args.local_csv:
        raise ValueError('--local-csv must be a basename within conformation/')
    systems = [root] if root.name in MEMBRANES else [root / m for m in MEMBRANES if (root / m).is_dir()]
    # Plot inputs
    jobs = []
    for system in systems:
        folder = system / 'conformation'
        paths = [folder / args.local_csv] if args.local_csv else sorted(folder.glob('local_bending*.csv'))
        if not paths or any(not path.is_file() for path in paths):
            print(f'Skipping {system}: no requested local-bending CSVs', file=sys.stderr)
            continue
        # CSV selection
        if len(paths) > 1:
            raise ValueError(f'{folder}: multiple local CSVs; select one with --local-csv')
        jobs.append((system, paths[0]))
    if not jobs:
        raise ValueError(f'No local-bending CSVs found beneath {root}')
    for system, path in jobs:
        plot_system(system, path, args.local_angle)


# Command-line entry point
if __name__ == '__main__':
    main(parser, run)
