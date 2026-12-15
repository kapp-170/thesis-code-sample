"""Read conformation CSVs and provide shared angular transformations and figure formatting.
The output helper saves figure files."""

# Imports
import argparse
from pathlib import Path
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np

# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / 'project_paths.py').is_file():
        sys.path.insert(0, str(directory))
        break

from analysis_helpers import find_system_dirs, read_csv, save_figure
from project_paths import PRETTY_NAMES


# Command-line configuration
def plotting_parser(description, histograms=True):
    """Build and return a parser for conformation CSV plots and optional histogram bins."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input-dir', type=Path, help='One system, e.g. wt_cpx/plasma_membrane')
    source.add_argument('--parent-dir', type=Path, help='Whole protein/membrane set for batch plotting')
    if histograms:
        p.add_argument('--bins', type=int, default=36, help='Histogram bins per angular axis')
    return p


# Data reading and input discovery
def system_directories(args):
    """Validate histogram settings and return configured system directories."""
    if getattr(args, 'bins', 36) < 2:
        raise ValueError('--bins must be at least 2')
    return find_system_dirs(args.input_dir, args.parent_dir, [],
                            'protein+membrane', replica_files=False)


def load_angles(path):
    """Remove replica padding; return source metadata and per-replica angle DataFrames."""
    metadata, data = read_csv(path)
    records = {}
    for replica in metadata['replicas']:
        prefix = replica + '_'
        table = data[[c for c in data if c.startswith(prefix)]].copy()
        table.columns = table.columns.str.removeprefix(prefix)
        # Result table
        table = table.loc[table.time_ns.notna()].reset_index(drop=True)
        if table.empty or table.frame.isna().any() or table.frame.duplicated().any():
            raise ValueError(f'{path}: empty or duplicate/missing frames for {replica}')
        if not np.isfinite(table.time_ns).all() or np.any(np.diff(table.time_ns) <= 0):
            raise ValueError(f'{path}: timestamps must increase for {replica}')
        records[replica] = table
    if not records:
        raise ValueError(f'{path}: no replica data')
    return metadata, records


# Geometry and calculations
def wrap_degrees(values):
    """Return angles wrapped to the half-open interval [-180, 180) degrees."""
    return (np.asarray(values) + 180) % 360 - 180


def broken_torsion(times, values):
    """Return time/angle arrays with NaN gaps at angular wrap crossings."""
    values = wrap_degrees(values)
    breaks = np.flatnonzero(np.abs(np.diff(values)) > 180) + 1
    return np.insert(np.asarray(times, dtype=float), breaks, np.nan), np.insert(values, breaks, np.nan)


def distribution(values, edges):
    """Return finite-sample histogram densities, or zeros when no samples remain."""
    values = np.asarray(values)
    counts, _ = np.histogram(values[np.isfinite(values)], bins=edges)
    return counts / counts.sum() / np.diff(edges) if counts.sum() else np.zeros(len(edges)-1)


# Plotting and figure formatting
def caption(metadata):
    """Return a caption describing the saved equilibration cutoff."""
    value = metadata.get('equilibration_time_ns')
    cutoff = 'not recorded' if value is None else f'{value:g} ns (elapsed from trajectory start)'
    return 'equilibration time cutoff: ' + cutoff


def title(metadata):
    """Return a readable system title from metadata names."""
    return ' / '.join(PRETTY_NAMES.get(name, name) for name in metadata['system_names'])


# Workflow and output
def finish(fig, path, text):
    # Figure formatting
    """Format, caption, save and close the figure. Returns None."""
    for ax in fig.axes:
        ax.xaxis.label.set_size(16)
        ax.yaxis.label.set_size(16)
        ax.title.set_size(18)
        ax.tick_params(labelsize=12)
        legend = ax.get_legend()
        if legend is not None:
            for label in legend.get_texts():
                label.set_size(12)
    if fig._suptitle is not None:
        fig._suptitle.set_size(18)
    # Figure caption
    fig.supxlabel('\n'.join(textwrap.wrap(text, width=120)), fontsize=10)
    save_figure(fig, path)
    plt.close(fig)


def main(parser, run):
    """Parse arguments and run the workflow, reporting CLI errors. Returns None."""
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f'error: {exc}\n')
