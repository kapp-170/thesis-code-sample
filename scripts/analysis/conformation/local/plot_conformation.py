"""Compare saved helix-segment and local bending angles after matching replica frames.
Write time-series and angle-distribution PNGs."""

# Imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conformation_plotting import (plotting_parser, system_directories, load_angles,
    wrap_degrees, broken_torsion, distribution, caption, title, finish, main)

from analysis_helpers import running_average, smoothing_window

HELIX = 'helix_internal_angle_deg'


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = plotting_parser(__doc__)
    p.add_argument('--helix-csv', help='Helix CSV filename; required if multiple helix CSVs exist')
    p.add_argument('--local-csv', help='Filename under conformation/; default: all local_bending*.csv')
    window = p.add_mutually_exclusive_group()
    window.add_argument("--window-ns", type=float, help="Requested smoothing duration in ns")
    window.add_argument("--window", type=int, default=50, help="Saved frames; plot reports ns equivalent")
    return p


# Selections and data preparation
def paired_records(helix, local):
    """Match replica frames and verify times; return paired tables and excluded-row count."""
    if set(helix) != set(local):
        raise ValueError('Helix and local CSVs must contain the same replicas')
    paired, dropped = {}, 0
    for replica, first in helix.items():
        second = local[replica]
        columns = [c for c in second if c.startswith(('angle_', 'torsion_'))]
        # Frame alignment
        result = first[['frame', 'time_ns', HELIX]].merge(
            second[['frame', 'time_ns', *columns]], on='frame', suffixes=('', '_local'), validate='one_to_one')
        if result.empty or not np.allclose(result.time_ns, result.time_ns_local, rtol=0, atol=1e-8):
            raise ValueError(f'{replica}: no common frames or mismatched timestamps')
        dropped += len(first) + len(second) - 2 * len(result)
        paired[replica] = result.drop(columns='time_ns_local').sort_values('frame')
    return paired, dropped


# Plotting and figure formatting
def angle_label(column):
    """Return the degree-labelled axis title for an angle column."""
    if column == HELIX:
        return 'Helical-axis\ninternal angle [°]'
    kind = 'Local torsion' if column.startswith('torsion_') else 'Local Cα angle'
    residues = '–'.join(column.split('_')[1:-1])
    return f'{kind}\n{residues} [°]'


def limits(column):
    """Return the physical angle bounds in degrees."""
    return (-180, 180) if column.startswith('torsion_') else (0, 180)


# Geometry and calculations
def values(table, column):
    """Return an angle column as an array, wrapping signed torsions."""
    result = table[column].to_numpy(dtype=float)
    return wrap_degrees(result) if column.startswith('torsion_') else result


# Plotting and figure formatting
def time_series_limits(records, column):
    """Return padded finite-data limits clipped to the physical angle range."""
    samples = np.concatenate([values(table, column) for table in records.values()])
    samples = samples[np.isfinite(samples)]
    lower_bound, upper_bound = limits(column)
    if not samples.size:
        return lower_bound, upper_bound
    low, high = samples.min(), samples.max()
    padding = max(1.0, .1 * (high - low))
    return max(lower_bound, low - padding), min(upper_bound, high + padding)


# Mean calculation and statistics
def smooth_records(records, columns, window=50, window_ns=None):
    """Return smoothed replica DataFrames and a window description; angular means are circular."""
    smoothed, descriptions = {}, []
    for replica, table in records.items():
        times = table.time_ns.to_numpy(dtype=float)
        try:
            count, description = smoothing_window(times, window, window_ns)
        except ValueError as exc:
            raise ValueError(f'{replica}: {exc}') from exc
        # Smoothed columns
        result = {}
        for column in columns:
            sample = values(table, column).copy()
            sample[~np.isfinite(sample)] = np.nan
            if column.startswith('torsion_'):
                radians = np.deg2rad(sample)
                centers, sine = running_average(times, np.sin(radians), count)
                _, cosine = running_average(times, np.cos(radians), count)
                # Window averages
                average = wrap_degrees(np.rad2deg(np.arctan2(sine, cosine)))
                average[np.hypot(sine, cosine) < 1e-12] = np.nan
            else:
                centers, average = running_average(times, sample, count)
            result[column] = average
        smoothed[replica] = pd.DataFrame({'time_ns': centers, **result})
        descriptions.append(f'{replica}: {description}')
    # Window description
    requested = f' Requested duration: {window_ns:g} ns.' if window_ns is not None else ''
    note = (' Running average; ' + '; '.join(descriptions) + '.' + requested
            + ' Full windows at mean timestamps; undefined windows omitted. Torsion: circular mean.')
    return smoothed, note


# Plotting and figure formatting
def plot_time_series(records, columns, colors, metadata, output, stem, note):
    """Save four panels of smoothed replica angle traces. Returns None."""
    time_range = (min(t.time_ns.min() for t in records.values()), max(t.time_ns.max() for t in records.values()))
    if time_range[0] == time_range[1]:
        time_range = (time_range[0] - .5, time_range[1] + .5)

    # Angle panels
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, layout='constrained')
    for ax, column in zip(axes, columns):
        for replica, table in records.items():
            x, y = table.time_ns.to_numpy(), values(table, column)
            if column.startswith('torsion_'):
                x, y = broken_torsion(x, y)
            # Replica traces
            ax.plot(x, y, color=colors[replica], linewidth=1.8, label=replica)
        ax.set(ylabel=angle_label(column), ylim=time_series_limits(records, column), xlim=time_range)
        ax.grid(alpha=.2)
        ax.legend(loc='best', ncol=len(records), fontsize=12)
    axes[-1].set_xlabel('Time [ns]')
    fig.suptitle(f'{title(metadata)} — conformation time series')
    finish(fig, output / f'{stem}_time_series.png', note + ' Torsion lines break at ±180°.')


def plot_distributions(records, columns, colors, metadata, output, stem, note, bins):
    """Save per-replica and pooled angle-density panels. Returns None."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for ax, column in zip(axes.flat, columns):
        edges = np.linspace(*limits(column), bins+1)
        pooled = []
        for replica, table in records.items():
            sample = values(table, column)
            pooled.append(sample)
            # Angle densities
            ax.stairs(distribution(sample, edges), edges, label=replica, color=colors[replica], linewidth=1.8)
        ax.stairs(distribution(np.concatenate(pooled), edges), edges, label='Pooled', color='black', linewidth=2.4, linestyle='--')
        ax.set(xlabel=angle_label(column), ylabel='Probability density [1/°]', xlim=limits(column))
        ax.legend(fontsize=9)
    fig.suptitle(f'{title(metadata)} — angle distributions')
    finish(fig, output / f'{stem}_distributions.png', note + ' Torsion axis edges are neighbours.')


def plot_pair(helix_path, local_path, bins, window=50, window_ns=None):
    """Load and match helix/local CSVs, then save their figures. Returns None."""
    helix_metadata, helix = load_angles(helix_path)
    local_metadata, local = load_angles(local_path)
    if helix_metadata['system_names'] != local_metadata['system_names'] or helix_metadata.get('equilibration_time_ns') != local_metadata.get('equilibration_time_ns'):
        raise ValueError('Helix/local system names and equilibration cutoffs must match')
    records, dropped = paired_records(helix, local)
    columns = [HELIX] + [c for c in next(iter(records.values())) if c.startswith(('angle_', 'torsion_'))]
    if len(columns) != 4:
        raise ValueError('Expected two local angles and one torsion')
    replicas = list(records)
    # Plot colors
    colors = dict(zip(replicas, plt.get_cmap('tab10').colors * (1 + len(replicas)//10)))
    geometry = f"PCA segments {helix_metadata.get('segment_1')} / {helix_metadata.get('segment_2')}; local residues {local_metadata.get('local_residues')}"
    base_caption = f'{caption(helix_metadata)}; {geometry}; straight helix = 180°. Matched frames only; {dropped} unmatched source rows excluded.'
    stem = 'local_bending_' + '_'.join(map(str, local_metadata['local_residues']))
    output = helix_path.parent / 'plots'
    smoothed, smoothing_note = smooth_records(records, columns, window, window_ns)
    plot_time_series(smoothed, columns, colors, helix_metadata, output, stem, base_caption + smoothing_note)
    plot_distributions(records, columns, colors, helix_metadata, output, stem, base_caption, bins)


# Workflow and output
def run(args):
    """Discover helix/local CSV pairs and save bending figures. Returns None."""
    jobs = []
    for system in system_directories(args):
        folder = system / 'conformation'
        helix = [folder / args.helix_csv] if args.helix_csv else sorted(folder.glob('helix_bending*.csv'))
        local = [folder / args.local_csv] if args.local_csv else sorted(folder.glob('local_bending*.csv'))
        if not helix or not local or any(not p.is_file() for p in helix + local):
            raise ValueError(f'Missing helix/local calculation CSVs in {folder}')
        if len(helix) > 1:
            raise ValueError(f'Multiple helix CSVs in {folder}; select one with --helix-csv to avoid overwriting the short plot names')
        jobs.extend((helix[0], l) for l in local)
    for helix_path, local_path in jobs:
        plot_pair(helix_path, local_path, args.bins, args.window, args.window_ns)


# Command-line entry point
if __name__ == '__main__':
    main(parser, run)
