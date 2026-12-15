"""Plot saved replica-mean helicity and time-averaged residue profiles, writing heatmap and
profile PNGs."""
# Imports
import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES

from project_paths import PRETTY_NAMES
from analysis_helpers import read_csv, save_figure, resolve_input, safe_output_path
from analysis_helpers import find_system_dirs as find_input_dirs
from helicity_plotting import heatmap, parse_highlights, hinge_rows, add_highlights, equilibration_caption


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="replica_mean_helicity.csv; profile CSV must be beside it")
    source.add_argument("--parent-dir", type=Path, help="Batch parent containing protein directories")
    p.add_argument("--system", choices=["protein", "protein+membrane"], default="protein")
    p.add_argument("--highlight-residues", nargs="+", help="Residues, e.g. 8 9 10 11")
    return p


# Data reading and input discovery
def load_replica_mean_helicity(path):
    """Return system names, times, residue IDs and validated helix-probability arrays."""
    metadata, data = read_csv(path)
    times = data["time[ns]"].to_numpy(dtype=float)
    resids = data.columns[1:].to_numpy(dtype=int)
    values = data.iloc[:, 1:].to_numpy(dtype=float)
    if not len(resids) or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("\nExpected helix probabilities between 0 and 1")
    return tuple(metadata["system_names"]), times, resids, values


# Plotting and figure formatting
def plot_system(path, highlight_residues):
    """Save one system's helicity heatmaps and residue profile. Returns None."""
    safe_output_path(path.parent)
    metadata, _ = read_csv(path)
    names, times, resids, values = load_replica_mean_helicity(path)
    selected = parse_highlights(highlight_residues, resids)
    count = metadata["n_replicas"]
    caption = f"{count} replica(s); analysed window {times[0]:g}–{times[-1]:g} ns"
    caption += "\n" + equilibration_caption(metadata)
    if count == 1:
        caption += "; between-replica variability unavailable"
    title = " / ".join(PRETTY_NAMES.get(name, name) for name in names)

    profile_metadata, profile = read_csv(path.with_name("residue_helicity_profile.csv"))
    if profile_metadata != metadata or not np.array_equal(profile["resid"], resids):
        raise ValueError("Profile and heatmap metadata/residues do not match")

    # Helicity heatmaps
    for detail in ([False, True] if selected else [False]):
        rows = hinge_rows(resids, selected) if detail else slice(None)
        fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
        image = heatmap(ax, times, resids[rows], values[:, rows], selected, cmap="Oranges", vmin=0, vmax=1)
        bar = fig.colorbar(image, ax=ax, ticks=np.linspace(0, 1, count+1) if count <= 10 else None)
        bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
        bar.set_label("Helix probability")
        ax.set_title(f"{title}: replica-mean helicity" + (" — hinge detail" if detail else ""))
        # Figure caption
        fig.supxlabel(caption, fontsize=10)
        save_figure(fig, path.with_name("replica_mean_helicity_hinge.png" if detail else "replica_mean_helicity.png"))
        plt.close(fig)

    # Residue profile
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    for name in metadata["replica_names"]:
        ax.plot(resids, profile[name], ".-", alpha=.5, linewidth=1, label=name, clip_on=False)
    ax.plot(resids, profile["mean_helix_probability"], ".-", color="black", label="Replica mean", linewidth=2, clip_on=False)
    add_highlights(ax, resids, selected, mode="plot")
    ax.set(xlabel="Residue", ylabel="Time-averaged helix probability", ylim=(0, 1),
           title=f"{title}: per-residue helicity")
    # Axis limits
    ax.set_xlim(left=0, right=len(resids)+1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    fig.supxlabel(caption + "; equal replica weights", fontsize=10)
    save_figure(fig, path.with_name("residue_helicity_profile.png"))
    plt.close(fig)


# Workflow and output
def run(args):
    """Discover saved residue-helicity summaries and plot each system. Returns None."""
    if args.csv:
        paths = [resolve_input(args.csv)]
    else:
        required = ["helicity/residue_helicity/replica_mean_helicity.csv",
                    "helicity/residue_helicity/residue_helicity_profile.csv"]
        directories = find_input_dirs(None, args.parent_dir, required, args.system,
                                      replica_files=False)
        # Input files
        paths = [directory / required[0] for directory in directories]
    for path in paths:
        plot_system(path, args.highlight_residues)


# Command-line entry point
if __name__ == "__main__":
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        p.exit(2, f"error: {exc}\n")
