"""Compare saved helicity across proteins or membrane systems. Write helicity time-series
and residue-comparison heatmap PNGs."""

# Imports
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from math import isclose

import sys
# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES

from helicity_plotting import equilibration_caption
from project_paths import PRETTY_NAMES
from analysis_helpers import read_csv, save_figure, safe_output_path, uniform_spacing
from analysis_helpers import resolve_input


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent-dir", type=Path, required=True, help="Parent containing protein directories and comparisons/ directory")
    p.add_argument("--system", choices=["protein", "protein+membrane"], default="protein")
    p.add_argument("--membrane",  type=str, choices=["plasma_membrane", "synaptic_vesicle"])
    window = p.add_mutually_exclusive_group()
    window.add_argument("--window-ns", type=float, help="Requested smoothing duration in ns")
    window.add_argument("--window", type=int, default=50, help="Saved frames; plot reports ns equivalent")
    return p


# Selections and data preparation
def filter_by_membrane(metadata: dict, data: pd.DataFrame, membrane: str) -> tuple[dict, pd.DataFrame]:
    """Filter comparison rows by membrane; return matching metadata and a DataFrame."""
    data = data[data["membrane"] == membrane].copy()

    if data.empty:
        raise ValueError("No data for the selected membrane")

    # Matching system metadata
    systems = [
        system
        for system in metadata["systems"]
        if (len(system["system_names"]) == 1 if not membrane else
            len(system["system_names"]) == 2 and system["system_names"][1] == membrane)
    ]
    metadata = {**metadata, "systems": systems}

    return metadata, data


# Data reading and input discovery
def load_helicity_comparison(csv_path: Path, membrane: str):
    """Validate comparison CSV data; return metadata and percentage-valued time series."""
    metadata, data = read_csv(csv_path, keep_default_na=False)
    required = ["protein", "membrane", "time[ns]", "mean_helicity[%]"]
    if data.empty or not set(required).issubset(data.columns):
        raise ValueError("Expected nonempty helicity comparison columns")
    metadata, data = filter_by_membrane(metadata, data, membrane)
    values = data[required[2:]].to_numpy(dtype=float)
    if not np.all(np.isfinite(values[:, [0, 1]])) or np.any((values[:, 1] < 0) | (values[:, 1] > 100)):
        raise ValueError("Invalid time or helicity values")
    for _, group in data.groupby(["protein", "membrane"], sort=False):
        if np.any(np.diff(group["time[ns]"].to_numpy(dtype=float)) <= 0):
            raise ValueError("Each system needs increasing timestamps")
    return metadata, data


# Mean calculation and statistics
def running_average(x, y, window):
    """Return averaged timestamps and values for complete moving windows."""
    if window < 1 or window > len(y):
        raise ValueError("Running-average window must be between 1 and the series length")
    y_smooth = np.convolve(y, np.ones(window) / window, mode="valid")
    x_smooth = np.convolve(x, np.ones(window) / window, mode="valid")
    return x_smooth, y_smooth


# Plotting and figure formatting
def plot_helicity_comparison(fig: plt.Figure, ax: plt.Axes, data: pd.DataFrame, system: str, membrane_arg: str, window=None, window_ns=None, metadata=None):
    """Draw smoothed protein/membrane traces on the supplied axes. Returns None."""
    colors = {"wt_cpx": "royalblue", "v4e_cpx": "saddlebrown", "a8e_cpx": "darkviolet",
              "endo": "mediumvioletred", "amphi": "darkturquoise", "epsin": "green"}
    membranes = list(dict.fromkeys(data["membrane"]))
    timestamps, times_lim = [], []
    for (protein, membrane), group in data.groupby(["protein", "membrane"], sort=False):
        # Time samples
        times = group["time[ns]"].to_numpy(dtype=float)
        mean = group["mean_helicity[%]"].to_numpy(dtype=float)
        label = PRETTY_NAMES[protein]
        if membrane and membrane != membranes[0]:
            label = "_nolegend_"
        color = colors.get(protein)
        dt = uniform_spacing(times)
        # Smoothing window
        window = max(1, int(np.floor(window_ns / dt + .5))) if window_ns is not None else window
        times, mean = running_average(times, mean, window)
        ax.plot(
            times,
            mean,
            color=color,
            label=label,
        )
        timestamps.append(dt)
        times_lim.append([times.max(), times.min()])
    if not all(isclose(dt, timestamps[0]) for dt in timestamps):
        raise ValueError("All simulations must have the same time spacing")
    # Frame interval
    dt = timestamps[0]

    ax.set_ylim(top=100)
    ax.set_xlim(
        left=min(t_min for _, t_min in times_lim),
        right=max(t_max for t_max, _ in times_lim),
    )
    # Axis labels
    ax.set_xlabel("Time [ns]", fontsize=16)
    ax.set_ylabel("Helicity [%]", fontsize=16)
    caption = f"Running average: {window} frames / {window * dt:g} ns"
    fig.supxlabel(caption + "\n" + equilibration_caption(metadata or {}), fontsize=10)
    handles, labels = ax.get_legend_handles_labels()

    # Legend
    ax.legend(
        handles=handles,
        fontsize=12,
        loc="best",
        ncol=2,
    )
    plt.tight_layout()


# Data reading and input discovery
def find_csv(parent_dir):
    """Locate and return the helicity-comparison CSV Path."""
    relative_csv = Path("comparisons/helicity/helicity_comparison.csv")
    path = resolve_input(parent_dir) / relative_csv
    if not path.is_file():
        raise ValueError(f"Missing comparison CSV: {path}; run calc_comparison_vs_time.py first")
    return path


# Input validation
def can_smooth(data, window, window_ns):
    """Validate that each system has regular samples and a full smoothing window. Returns None."""
    for _, group in data.groupby(["protein", "membrane"]):
        dt = uniform_spacing(group["time[ns]"].to_numpy())
        frames = max(1, int(np.floor(window_ns / dt + .5))) if window_ns is not None else window
        if frames > len(group):
            raise ValueError("Cannot smooth, window size exceeds number of frames")


# Data reading and input discovery
def load_comparison_profiles(parent, membrane, proteins):
    """Load residue profiles; an empty membrane selects the protein-only layout."""
    comparisons = []
    for protein_set in proteins:
        profile_set = []
        for protein in protein_set:
            path = parent / protein / membrane / "helicity/residue_helicity/residue_helicity_profile.csv"
            metadata, profile = read_csv(path)
            expected_names = [protein, membrane] if membrane else [protein]
            if metadata.get("system_names") != expected_names:
                raise ValueError(f"Profile system metadata does not match: {path}")
            residues = profile["resid"].to_numpy(dtype=float)
            values = profile["mean_helix_probability"].to_numpy(dtype=float)
            if (not len(residues) or not np.all(np.isfinite(residues))
                    or np.any(residues != np.floor(residues))
                    or np.any(np.diff(residues) != 1)
                    or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1))):
                raise ValueError(f"Invalid residue IDs or helix probabilities: {path}")
            residues = residues.astype(int)
            if set(protein_set) == {"wt_cpx", "a8e_cpx", "v4e_cpx"} and profile_set and not np.array_equal(residues, profile_set[0][0]):
                raise ValueError(f"Complexin profile residue axes do not match: {path}")
            profile_set.append((residues, values))
        comparisons.append((protein_set, profile_set))
    return comparisons


# Plotting and figure formatting
def plot_residue_comparison(fig, ax, proteins, profiles):
    """Draw per-protein helicity profiles, leaving absent residue cells dark grey."""
    residue_min = min(residues.min() for residues, _ in profiles)
    residue_max = max(residues.max() for residues, _ in profiles)
    residues = np.arange(residue_min, residue_max + 1)
    probabilities = np.ma.masked_all((len(proteins), len(residues)))
    for row, (profile_residues, values) in enumerate(profiles):
        probabilities[row, profile_residues - residue_min] = values
    cmap = plt.get_cmap("OrRd")
    cmap.set_bad("darkgrey")
    image = ax.imshow(probabilities, aspect="auto", interpolation="nearest",
                      cmap=cmap, norm=PowerNorm(gamma=3, vmin=0, vmax=1),
                      extent=(residues[0] - .5, residues[-1] + .5, len(proteins) - .5, -.5))
    ax.set_yticks(range(len(proteins)), [PRETTY_NAMES.get(p, p) for p in proteins])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Residue")
    bar = fig.colorbar(image, ax=ax, ticks=[0, .4, .6, .8, .9, 1])
    bar.set_label("Time-averaged helix probability")
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1))


def plot_csv(csv_path, system, membrane, window, window_ns):
    """Load a comparison CSV and save its smoothed helicity figure. Returns None."""
    safe_output_path(csv_path.parent)
    metadata, data = load_helicity_comparison(csv_path, membrane)
    can_smooth(data, window, window_ns)

    proteins = (["wt_cpx", "v4e_cpx", "a8e_cpx"], ["amphi", "endo", "epsin"])
    profiles = load_comparison_profiles(csv_path.parents[2], membrane, proteins)

    fig, ax = plt.subplots(figsize=(8, 8))
    plot_helicity_comparison(fig, ax, data, system, membrane, window, window_ns, metadata)

    # Figure output
    suffix = ({"plasma_membrane": "_pm", "synaptic_vesicle": "_sv"}[membrane]
              if system == "protein+membrane" else "")
    output_path = csv_path.parent / f"comparison_vs_time{suffix}.png"
    save_figure(fig, output_path)
    plt.close(fig)
    for index, (protein_set, profile_set) in enumerate(profiles):
        fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
        plot_residue_comparison(fig, ax, protein_set, profile_set)
        name = "comparison_vs_resid_cpx" if index == 0 else "comparison_vs_resid_rest"
        save_figure(fig, csv_path.parent / f"{name}{suffix}.png")
        plt.close(fig)


# Workflow and output
def run(args: argparse.Namespace):
    """Validate smoothing settings and save the helicity comparison figure. Returns None."""
    if (args.window is not None and args.window < 1) or (args.window_ns is not None and (not np.isfinite(args.window_ns) or args.window_ns <= 0)):
        raise ValueError("--window must be at least 1; --window-ns must be positive and finite")
    if args.system == "protein+membrane" and not args.membrane:
        raise ValueError("--membrane must be specified; choices are: 'plasma_membrane', 'synaptic_vesicle', 'all' ")
    elif args.system == "protein":
        args.membrane = ""
    path = find_csv(args.parent_dir)
    plot_csv(path, args.system, args.membrane, args.window, args.window_ns)


# Command-line entry point
if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        p.exit(2, f"error: {exc}\n")
