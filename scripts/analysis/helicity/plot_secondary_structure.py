"""Plot saved DSSP assignments as individual or stacked replica heatmaps and write PNGs,
including residue-detail views when requested."""

# Imports
import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES
from project_paths import PRETTY_NAMES
from analysis_helpers import resolve_input, replica_directories, save_figure, safe_output_path, read_csv
from analysis_helpers import find_system_dirs as find_input_dirs
from helicity_io import load_secondary_structure
from helicity_plotting import heatmap, parse_highlights, hinge_rows, equilibration_caption


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="Single secondary_structure.csv")
    source.add_argument("--input-dir", type=Path, help="System directory containing secondary_structure.csv of all replicas")
    source.add_argument("--parent-dir", type=Path, help="Batch parent containing protein directories")
    p.add_argument("--system", choices=["protein", "protein+membrane"], default="protein")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--stack", action="store_true", help="Stack replicas separately for each system")
    mode.add_argument("--replica-only", action="store_true", help="Separate figure per replica (default)")
    p.add_argument("--highlight-residues", nargs="+", help="Residues, e.g. 8 9 10 11")
    p.add_argument("--output-dir", type=Path)
    return p


# Plotting and figure formatting
def draw_replicas(records, selected, output, detail=False, cutoff_metadata=None):
    """Save DSSP heatmaps for the supplied replicas, optionally zooming to highlights. Returns None."""
    resids = records[0][2]
    if any(not np.array_equal(record[2], resids) for record in records):
        raise ValueError("Replica residue axes do not match")
    rows = hinge_rows(resids, selected) if detail else slice(None)
    fig, axes = plt.subplots(len(records), 1, figsize=(12, 3.5*len(records)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    # Heatmap colors
    cmap = ListedColormap(["mediumorchid", "darkorange", "cornflowerblue"])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5], cmap.N)
    for ax, (names, times, _, states) in zip(axes[:, 0], records):
        image = heatmap(ax, times, resids[rows], states[:, rows], selected, cmap=cmap, norm=norm)

    # Replica time limits
    starts = [r[1][0] - (r[1][1]-r[1][0])/2 for r in records]
    stops = [r[1][-1] + (r[1][1]-r[1][0])/2 for r in records]
    axes[0, 0].set_xlim(min(starts), max(stops))
    bar = fig.colorbar(image, ax=list(axes[:, 0]), ticks=[0, 1, 2], fraction=.025)
    bar.ax.set_yticklabels(["Coil / Loop", "Helix", "Sheet"])
    if detail:
        # Figure title
        fig.suptitle("Hinge detail: highlighted residues and two neighbours on each side")
    save_figure(fig, output)
    plt.close(fig)


def plot_system(paths, args, system_dir=None):
    """Load one system and save individual or stacked DSSP heatmaps. Returns None."""
    records = [load_secondary_structure(path) for path in paths]
    if len({r[0][:-1] for r in records}) != 1:
        raise ValueError("Cannot stack different systems")
    if system_dir is not None and any(record[0][-1] != path.parents[1].name for path, record in zip(paths, records)):
        raise ValueError("Replica metadata does not match directory")
    metadata_by_names = {record[0]: read_csv(path)[0] for path, record in zip(paths, records)}

    # Residue selection
    selected = parse_highlights(args.highlight_residues, records[0][2])

    for record in records:
        parse_highlights([str(i) for i in selected], record[2])

    if args.replica_only:
        # Replica figure groups
        groups = [
            ( [record],
              Path(args.output_dir) / record[0][-1] if args.output_dir else path.parent,
              "secondary_structure"
              ) for path, record in zip(paths, records)
        ]
    else:
        destination = args.output_dir or system_dir / "helicity/secondary_structure"
        groups = [(records, Path(destination), "secondary_structure_stacked")]

    for group, destination, stem in groups:
        safe_output_path(destination)
        cutoff_metadata = {"systems": [metadata_by_names[record[0]] for record in group]}
        draw_replicas(group, selected, destination / f"{stem}.png", cutoff_metadata=cutoff_metadata)
        if selected:
            draw_replicas(group, selected, destination / f"{stem}_hinge.png", detail=True,
                          cutoff_metadata=cutoff_metadata)


# Workflow and output
def run(args):
    """Discover DSSP inputs and save the requested heatmap figures. Returns None."""
    if args.stack and args.csv:
        raise ValueError("--stack requires --input-dir or --parent-dir")
    if args.parent_dir and args.output_dir:
        raise ValueError("Custom --output-dir is not supported for batch plotting")
    if args.csv:
        plot_system([resolve_input(args.csv)], args)
        return
    # Required inputs
    required = ["secondary_structure/secondary_structure.csv"]
    directories = find_input_dirs(args.input_dir, args.parent_dir, required, args.system)
    for directory in directories:
        paths = [replica / required[0] for replica in replica_directories(directory, required)]
        plot_system(paths, args, directory)


# Command-line entry point
if __name__ == "__main__":
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        p.exit(2, f"error: {exc}\n")
