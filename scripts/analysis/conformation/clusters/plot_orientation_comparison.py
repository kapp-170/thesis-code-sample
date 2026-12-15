"""Compare saved general, straight and bent helix orientations for one protein. Write
orientation comparison PNGs and print summary statistics."""

# Imports
import argparse
from pathlib import Path
import sys
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter

# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script")

from analysis_helpers import is_replica, read_csv, replica_directories, resolve_input, save_figure
from project_paths import MEMBRANES, PRETTY_NAMES

CONFORMATIONS = ("general", "straight", "bent")
LABELS = {"general": "All", "straight": "Straight", "bent": "Bent"}
CSV_SUBPATH = Path("orientation") / "orientation.csv"
CLUSTER_SUBPATH = Path("conformation") / "cluster"
QUANTITIES = {
    "insertion_depth_nm": "Insertion depth [nm]",
    "tilt_deg": "Tilt [°]",
    "azimuth_deg": "Azimuth [°]",
}
CIRCULAR = {"azimuth_deg", "membrane_roll_deg"}
COLORS = {"plasma_membrane": "#684caf", "synaptic_vesicle": "#d9801c"}


# Command-line configuration
def parser():
    """Build the comparison CLI for one protein."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--compare", choices=["membrane", "membranes", "clusters"], default="membranes")
    p.add_argument("--aa-dir", type=Path, required=True,
                   help="One protein directory containing membrane folders")
    p.add_argument("--membrane", choices=MEMBRANES, help="Required for clusters")
    p.add_argument("--distribution", action="store_true",
                   help="Include half-violins; only allowed for membrane comparisons")
    p.add_argument("--output-dir", type=Path,
                   help="Figure directory, relative to project root")
    return p


# Data reading and input discovery
def load_conformation(root, membrane, conformation):
    """Pool replica CSVs for general orientation, or read one cluster CSV."""
    system = root / membrane
    if not system.is_dir():
        print(f"Missing system: {system}")
        return None

    if conformation == "general":
        # Only the general orientation has per-replica inputs.
        has_replicas = any(is_replica(child) and child.is_dir() for child in system.iterdir())
        if not has_replicas:
            print(f"No replicas: {system}")
            return None
        replicas = replica_directories(system, [])
        paths = [replica / CSV_SUBPATH for replica in replicas]
    else:
        paths = [system / CLUSTER_SUBPATH / conformation / CSV_SUBPATH]

    tables, sources = [], []
    for path in paths:
        if not path.is_file():
            print(f"Missing CSV: {path}")
            continue
        metadata, table = read_csv(path)
        if table.empty or not set(QUANTITIES).issubset(table.columns):
            raise ValueError(f"{path}: expected nonempty orientation columns")
        table = table[list(QUANTITIES)].astype(float)
        if np.isinf(table.to_numpy()).any():
            raise ValueError(f"{path}: infinite orientation values")
        tables.append(table)
        sources.append(str(path))
    if not tables:
        return None

    values = {}
    for column in QUANTITIES:
        samples = [table[column].to_numpy() for table in tables]
        sample = np.concatenate(samples)
        sample = sample[np.isfinite(sample)]
        if column in CIRCULAR:
            sample = (sample + 180) % 360 - 180
        values[column] = sample

    # Keep azimuth and tilt paired within the same saved frame.
    pair_tables = [table[["azimuth_deg", "tilt_deg"]].to_numpy() for table in tables]
    pairs = np.concatenate(pair_tables)
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    return {"values": values, "pairs": pairs, "sources": sources}


# Mean calculation and statistics
def summary(values, circular=False):
    """Return arithmetic mean/sample SD or circular mean/SD in the input units."""
    if not len(values):
        return np.nan, np.nan
    if not circular:
        return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
    resultant = np.mean(np.exp(1j * np.deg2rad(values)))
    length = min(1., abs(resultant))
    if length < 1e-12:
        return np.nan, np.inf
    mean = (np.degrees(np.angle(resultant)) + 180) % 360 - 180
    return float(mean), float(np.degrees(np.sqrt(-2 * np.log(length))))


def print_statistics(data, title, conformations, groups):
    """Print saved-frame statistics and the input source counts."""
    print(f"\n{title}: saved frames; SD is frame spread, not uncertainty between replicas.")
    for conformation in conformations:
        for group in groups:
            system = data.get((conformation, group))
            if system is None:
                print(f"{conformation} / {group}: no data")
                continue
            source_count = len(system["sources"])
            source_kind = "replica CSVs" if conformation == "general" else "cluster CSV"
            print(f"\n{conformation} / {group}: {source_count} {source_kind}")
            for column, values in system["values"].items():
                mean, sd = summary(values, column in CIRCULAR)
                method = "circular" if column in CIRCULAR else "arithmetic/sample"
                print(f"  {column}: mean = {mean:.6g}, SD = {sd:.6g}, n = {len(values)} ({method})")


# Geometry and calculations
def compact_angles(samples):
    """Return samples shifted by multiples of 360 degrees onto a shared arc using its largest gap."""
    nonempty = [values for values in samples if len(values)]
    if not nonempty:
        return samples
    angles = np.unique(np.concatenate(nonempty) % 360)
    gaps = np.diff(np.r_[angles, angles[0] + 360])
    start = angles[(np.argmax(gaps) + 1) % len(angles)]
    width = 360 - np.max(gaps)
    shift = 360 * np.floor((start + width / 2 + 180) / 360)
    return [(values - start) % 360 + start - shift for values in samples]


# Plotting and figure formatting
def plot_quantity(data, column, conformations=CONFORMATIONS, groups=MEMBRANES, distribution=True):
    """Plot pooled-frame medians and Tukey boxes, optionally with half-violins."""
    # Angular medians use the shared arc returned by compact_angles, rather than
    # the raw wrapped angles. Printed summary statistics report means instead.
    fig, ax = plt.subplots(figsize=(13, 7), layout="constrained")
    plotted_ranges = []
    keys = [(conformation, group) for conformation in conformations for group in groups]
    samples = [data[key]["values"][column] if data.get(key) else np.array([])
               for key in keys]
    if column in CIRCULAR:
        # Pooled samples
        samples = compact_angles(samples)
    plotted = dict(zip(keys, samples))
    for position, conformation in enumerate(conformations):
        samples = [plotted[(conformation, group)] for group in groups]
        for group, direction, values in zip(groups, (0,) if len(groups) == 1 else (-1, 1), samples):
            if not len(values):
                ax.text(position + direction * .2, .02, f"{PRETTY_NAMES.get(group, group)}\nno data",
                        transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
                continue
            plotted_ranges.append((float(np.min(values)), float(np.max(values))))
            center = position + direction * .025
            # Half-violin density
            if distribution and len(values) > 1 and np.ptp(values) > 1e-10:
                violin = ax.violinplot(values, positions=[center], widths=.85,
                                      showextrema=False, points=150, bw_method="scott")
                body = violin["bodies"][0]
                vertices = body.get_paths()[0].vertices
                vertices[:, 0] = (np.minimum(vertices[:, 0], center) if direction < 0
                                  else np.maximum(vertices[:, 0], center))
                # Violin styling
                body.set(facecolor=COLORS[group], edgecolor="black", alpha=.85, linewidth=1.5)
            ax.boxplot(values, positions=[position + direction * .19], widths=.13,
                       patch_artist=True, manage_ticks=False, whis=1.5,
                       boxprops={"facecolor": COLORS[group], "alpha": .5 if distribution else .85, "linewidth": 1.5},
                       medianprops={"color": "black", "linewidth": 2},
                       flierprops={"marker": "o", "markersize": 2, "markerfacecolor": "none",
                                   "markeredgecolor": "black", "alpha": .3})
    if plotted_ranges:
        # Plot limits
        lower = min(bounds[0] for bounds in plotted_ranges)
        upper = max(bounds[1] for bounds in plotted_ranges)
        padding = .05 * (upper - lower) if upper > lower else max(abs(lower) * .05, .05)
        ax.set_ylim(lower - padding, upper + 3*padding)
    ax.set_xticks(range(len(conformations)), [LABELS[p] for p in conformations])
    ax.set_xlim(-.6, len(conformations) - .4)
    # Axis labels
    ax.set_ylabel(QUANTITIES[column], fontsize=16)
    ax.tick_params(axis="y", labelsize=12)
    ax.tick_params(axis="x", labelsize=16)

    # Include the physical reference and add one labeled tick/gridline between
    # each pair of automatic ticks. Preserve limits: set_yticks can expand them.
    reference = {"insertion_depth_nm": 0., "azimuth_deg": -90., "tilt_deg": 90.}.get(column)
    lower, upper = ax.get_ylim()
    if reference is not None:
        margin = .03 * (upper - lower)
        ax.set_ylim(min(lower, reference - margin), max(upper, reference + margin))
    limits = ax.get_ylim()
    ticks = ax.get_yticks()
    ax.set_yticks(np.sort(np.r_[ticks, (ticks[:-1] + ticks[1:]) / 2]))
    ax.set_ylim(limits)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=.35)
    if reference is not None:
        ax.axhline(reference, color="darkred", alpha=.85, linewidth=1.5,
                   linestyle="--", zorder=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black",
                             label=PRETTY_NAMES.get(name, name)) for name in groups],
              loc="upper center", ncol=2, fontsize=16)
    return fig


# Geometry and calculations
def azimuth_tilt_histogram(pairs):
    """Return raw probability per 1°×1° bin with periodic azimuth and no smoothing."""
    if len(pairs) and np.any((pairs[:, 1] < 0) | (pairs[:, 1] > 180)):
        raise ValueError("Tilt must be between 0 and 180 degrees")
    counts, theta, radius = np.histogram2d(
        pairs[:, 0] % 360, pairs[:, 1],
        bins=(np.linspace(0, 360, 361), np.linspace(0, 180, 181)))
    probability = counts
    if probability.sum():
        probability /= probability.sum()
    return probability, np.deg2rad(theta), radius


# Plotting and figure formatting
def plot_azimuth_tilt(data, conformations, groups):
    """Return polar joint-probability heatmaps with shared bins and color scale."""
    rows, cols = len(groups), len(conformations)
    slots = [(r, c, conformation, group)
             for r, group in enumerate(groups)
             for c, conformation in enumerate(conformations)]
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 5.4 * rows + .5),
                             subplot_kw={"projection": "polar"}, squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(hspace=.14, rect=(0, 0, 1, .96))
    histograms = {}
    for _, _, conformation, group in slots:
        system = data.get((conformation, group))
        pairs = system["pairs"] if system else np.empty((0, 2))
        histograms[conformation, group] = azimuth_tilt_histogram(pairs)
    maximum = max((h[0].max() for h in histograms.values()), default=0.)
    norm = Normalize(0, maximum if maximum > 0 else 1.)
    active = []
    for ax in axes.flat:
        ax.set_visible(False)
    for row, col, conformation, group in slots:
        ax = axes[row, col]
        ax.set_visible(True)
        active.append(ax)
        probability, theta, radius = histograms[conformation, group]
        ax.grid(False)
        mesh = ax.pcolormesh(theta, radius, probability.T, cmap="hot_r", norm=norm,
                             shading="flat", rasterized=True, zorder=1)
        ax.set_ylim(0, 180)
        ax.set_theta_zero_location("E")
        ax.set_rlabel_position(22.5)
        ax.set_yticks([45, 90, 135, 180], labels=["45°", "90°", "135°", "180°"])
        ax.set_thetagrids(np.arange(0, 360, 45))
        # Draw gridlines above the heatmap in every polar panel.
        ax.set_axisbelow(False)
        ax.grid(True, color="0.45", linewidth=1, alpha=.8)
        ax.set_title(LABELS[conformation], pad=36, fontsize=18)
        if not probability.any():
            ax.text(.5, .5, "No paired data", transform=ax.transAxes, ha="center")
    colorbar = fig.colorbar(mesh, ax=active, orientation="horizontal", shrink=.65, pad=.06,
                           aspect=40,
                           format=PercentFormatter(xmax=1.))
    colorbar.set_label("Probability", fontsize=16)
    return fig


# Selections and data preparation
def comparison_inputs(args):
    """Validate one protein root and return ordered membrane groups and title."""
    root = resolve_input(args.aa_dir)
    if not root.is_dir():
        raise ValueError(f"Missing input root: {root}")
    if args.compare == "clusters":
        if args.membrane is None:
            raise ValueError("Cluster comparison requires --membrane")
        if args.distribution:
            raise ValueError("--distribution is not allowed with --compare clusters")
        membranes = [args.membrane]
        membrane_title = PRETTY_NAMES[args.membrane]
    else:
        if args.membrane is not None:
            raise ValueError("--membrane is only used with --compare clusters")
        membranes = list(MEMBRANES)
        membrane_title = "PM / SV"
    protein_title = PRETTY_NAMES.get(root.name, root.name)
    title = f"{protein_title} — {membrane_title}"
    inputs = [(membrane, root, membrane) for membrane in membranes]
    return inputs, title


# Workflow and output
def run(args):
    """Load saved orientations, print statistics and save comparison figures."""
    inputs, title = comparison_inputs(args)
    groups = [group for group, _, _ in inputs]
    data = {}
    for conformation in CONFORMATIONS:
        for group, root, membrane in inputs:
            data[conformation, group] = load_conformation(root, membrane, conformation)
    print_statistics(data, title, CONFORMATIONS, groups)
    if not any(data.values()):
        raise ValueError("No orientation CSVs found in the selected systems")

    if args.output_dir:
        output_dir = resolve_input(args.output_dir)
    elif args.compare == "clusters":
        output_dir = inputs[0][1] / args.membrane / "conformation/cluster/comparisons/orientation"
    else:
        output_dir = inputs[0][1] / "comparisons" / "orientation"
    suffix = "_membranes"
    if args.compare == "clusters":
        suffix = "_" + PRETTY_NAMES[args.membrane].lower()

    for column in QUANTITIES:
        fig = plot_quantity(data, column, CONFORMATIONS, groups, args.distribution)
        quantity = column.split("_")[0]
        try:
            save_figure(fig, output_dir / f"{quantity}{suffix}.png")
        finally:
            plt.close(fig)

    # Match the original cluster-style comparison with three polar panels.
    if args.compare == "clusters":
        fig = plot_azimuth_tilt(data, CONFORMATIONS, groups)
        try:
            save_figure(fig, output_dir / f"azimuth_tilt{suffix}.png")
        finally:
            plt.close(fig)


def main():
    """Parse arguments and run the workflow, reporting CLI errors. Returns None."""
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as exc:
        p.exit(2, f"error: {exc}\n")


# Command-line entry point
if __name__ == "__main__":
    main()
