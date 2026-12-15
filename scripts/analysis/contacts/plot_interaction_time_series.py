"""Plot saved atomistic interaction counts as stacked replica traces with a shared-frame
mean. Write PNGs for individual systems or selected comparisons."""

import argparse
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from contact_summary_helpers import discover, comparison_dir, finish
from contact_occupancy import MEMBRANE_SUFFIXES
from interaction_counts import COUNT_FILES, load_counts
from analysis_helpers import resolve_input, running_average, save_figure, safe_output_path


# Command-line configuration
def panel_spec(value):
    """Parse and validate a protein, membrane and interaction panel specification."""
    parts = value.split(':')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('Use PROTEIN:MEMBRANE:hbonds or PROTEIN:MEMBRANE:charged')
    protein, membrane, kind = parts
    membrane = {'pm': 'plasma_membrane', 'sv': 'synaptic_vesicle'}.get(membrane, membrane)
    if (not protein or protein in ('.', '..') or '/' in protein or '\\' in protein
            or membrane not in MEMBRANE_SUFFIXES or kind not in COUNT_FILES):
        raise argparse.ArgumentTypeError('Invalid protein, membrane or interaction in --panel')
    return protein, membrane, kind


# Mean calculation and statistics
def smooth_trace(table, step, window=50, window_ns=None):
    """Use full windows within continuous frame segments, with mean timestamps."""
    if window < 1:
        raise ValueError('--window must be positive')
    if window_ns is not None and (not np.isfinite(window_ns) or window_ns <= 0):
        raise ValueError('--window-ns must be positive and finite')
    if table.empty:
        return np.array([]), np.array([]), 'no observed samples'
    times, frames = table.time_ns.to_numpy(float), table.frame.to_numpy(float)
    intervals = np.diff(times) / np.diff(frames) * step
    dt = float(np.median(intervals)) if len(intervals) else None
    count = window
    if window_ns is not None:
        if dt is None or not np.allclose(intervals, dt, rtol=1e-5, atol=1e-8):
            raise ValueError('--window-ns requires regular sampling and at least two samples')
        count = max(1, int(np.floor(window_ns / dt + .5)))
    breaks = np.diff(frames) != step
    if dt is not None:
        breaks |= ~np.isclose(np.diff(times), dt, rtol=1e-5, atol=1e-8)
    xs, ys = [], []
    for indices in np.split(np.arange(len(table)), np.flatnonzero(breaks) + 1):
        if len(indices) < count:
            warnings.warn(f'Skipping {len(indices)}-sample segment shorter than window {count}', stacklevel=2)
            continue
        x, y = running_average(times[indices], table['count'].to_numpy(float)[indices], count)
        if xs:
            xs.append(np.array([np.nan]))
            ys.append(np.array([np.nan]))
        xs.append(x)
        ys.append(y)
    note = f'{count} frames' + (f' ({count * dt:g} ns)' if dt is not None else '')
    return (np.concatenate(xs) if xs else np.array([]),
            np.concatenate(ys) if ys else np.array([]), note)


def panel_traces(meta, data, replicas, window=50, window_ns=None):
    """Return smoothed replica traces and their common-frame mean with window descriptions."""
    traces, notes = {}, []
    for replica in replicas:
        part = data.loc[data[replica].notna(), ['frame', 'time_ns', replica]].rename(columns={replica: 'count'})
        x, y, note = smooth_trace(part, meta['step'], window, window_ns)
        traces[replica] = (x, y)
        notes.append(f'{replica}: {note}')
    # Require every listed replica; an entirely missing replica leaves no mean.
    common = data.loc[data[replicas].notna().all(axis=1)]
    mean = common[['frame', 'time_ns']].copy()
    mean['count'] = common[replicas].mean(axis=1)
    x, y, _ = smooth_trace(mean, meta['step'], window, window_ns)
    traces['Mean'] = (x, y)
    return traces, '; '.join(notes)


# Plotting and figure formatting
def plot_panels(panels, window=50, window_ns=None):
    """Return stacked replica-count panels with shared time axes and matching count scales."""
    # Panels are (protein, membrane, kind, metadata, data, replicas).
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.5 * len(panels)),
                             sharex=True, squeeze=False, layout='constrained')
    maxima, notes, any_points = {}, [], False
    for ax, (protein, membrane, kind, meta, data, replicas) in zip(axes[:, 0], panels):
        traces, note = panel_traces(meta, data, replicas, window, window_ns)
        notes.append(f'{protein}/{MEMBRANE_SUFFIXES[membrane]}/{kind}: {note}')
        for replica, (x, y) in traces.items():
            mean = replica == 'Mean'
            color = 'black' if mean else plt.get_cmap('tab10')((int(replica[1:]) - 1) % 10)
            ax.plot(x, y, color=color, linewidth=2 if mean else .9, label=replica,
                    marker='.' if len(x) == 1 else None, zorder=3 if mean else 2)
            if np.isfinite(y).any():
                any_points = True
                maxima[kind] = max(maxima.get(kind, 0), float(np.nanmax(y)))
        ax.set_title(f'{protein} / {membrane}')
        ax.set_ylabel('Number of H-bonds' if kind == 'hbonds' else 'Number of charged contacts')
        ax.grid(alpha=.2)
        ax.legend(ncol=len(traces), fontsize=9)
    for ax, panel in zip(axes[:, 0], panels):
        ax.set_ylim(0, max(1, maxima.get(panel[2], 0) * 1.1))
    axes[-1, 0].set_xlabel('Absolute trajectory time [ns]')
    if not any_points:
        plt.close(fig)
        raise ValueError('No complete smoothing windows; reduce --window or use --window 1')
    fig.supxlabel('Full-window running averages; black mean uses common observed replica samples.\n'
                  + '\n'.join(notes), fontsize=8)
    return fig


# Workflow and output
def run(args):
    """Load selected count panels and save their stacked time-series figures."""
    root = resolve_input(args.aa_dir)
    options = argparse.Namespace(aa_dir=root, cg_dir=None, input_dir=None, parent_dir=None)
    # Discovery validates the root and excludes nested controls.
    if args.panel:
        batches = [args.panel]
    else:
        systems, _ = discover(options, COUNT_FILES['hbonds'])
        batches = [[(s.parent.name, s.name, kind) for kind in COUNT_FILES] for s in systems]
    if args.output and len(batches) != 1:
        raise ValueError('--output requires explicit --panel selections or a single discovered system')
    for specs in batches:
        panels = []
        for protein, membrane, kind in specs:
            system = root / protein / membrane
            selected = argparse.Namespace(aa_dir=None, cg_dir=None, input_dir=system, parent_dir=None)
            discover(selected, COUNT_FILES[kind])
            meta, data, replicas = load_counts(system, kind)
            panels.append((protein, membrane, kind, meta, data, replicas))
        systems = {(p, m) for p, m, _ in specs}
        folder = (root / specs[0][0] / specs[0][1] / 'contacts'
                  if len(systems) == 1 else comparison_dir(root))
        name = 'interaction_counts_' + '__'.join(f'{p}_{MEMBRANE_SUFFIXES[m]}_{k}' for p, m, k in specs) + '.png'
        output = safe_output_path(args.output or folder / 'plots' / name)
        fig = plot_panels(panels, args.window, args.window_ns)
        try:
            save_figure(fig, output)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aa-dir', type=Path, required=True)
    p.add_argument('--panel', type=panel_spec, action='append')
    p.add_argument('--output', type=Path, help='Optional figure path')
    window = p.add_mutually_exclusive_group()
    window.add_argument('--window', type=int, default=50, help='Saved samples per window; 1 for raw values (default: 50)')
    window.add_argument('--window-ns', type=float, help='Running-average duration in ns')
    finish(p, run)
