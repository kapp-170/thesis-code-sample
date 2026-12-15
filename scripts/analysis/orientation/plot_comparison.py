"""Compare saved helix orientation distributions across proteins, membranes, resolutions or
strain conditions. Write comparison PNGs and print pooled-frame summary statistics."""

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
from project_paths import ANALYSIS_ROOT, MEMBRANES, PRETTY_NAMES, PROTEINS

CSV_SUBPATH = Path("orientation") / "orientation.csv"
QUANTITIES = {
    "insertion_depth_nm": "Insertion depth [nm]",
    "tilt_deg": "Tilt [°]",
    "azimuth_deg": "Azimuth [°]",
    #"membrane_roll_deg": "Membrane roll [°]",
}
CIRCULAR = {"azimuth_deg", "membrane_roll_deg"}
COLORS = {"AA": "#684caf", "CG": "#d9801c",
          "plasma_membrane": "#684caf", "synaptic_vesicle": "#d9801c",
          "unstrained": "#684caf", "strained": "#d9801c"
}
OUTPUT = {
    "resolution": ANALYSIS_ROOT / "comparisons" / "orientation",
    "strain": ANALYSIS_ROOT / "CHARMM36m" / "protein+membrane" / "comparisons" / "orientation"
}


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--compare", choices=["membrane", "membranes", "resolution", "proteins", "strain"], default="membrane")
    p.add_argument("--aa-dir", type=Path, help="AA parent containing protein folders")
    p.add_argument("--cg-dir", type=Path, help="CG parent containing protein folders")
    p.add_argument("--membrane", choices=MEMBRANES, help="plasma_membrane or synaptic_vesicle")
    p.add_argument("--distribution", action="store_true",
                   help="Show the existing half-violin distributions alongside boxes")
    p.add_argument("--proteins", nargs="+", choices=PROTEINS, default=list(PROTEINS),
                   help="Proteins to compare, in plotting order")
    p.add_argument("--output-dir", type=Path,
                   help="Figure directory; relative paths resolve from project root; default depends on --compare mode")
    return p


# Data reading and input discovery
def load_system(root, protein, membrane):
    """Return pooled finite values, replica counts and cutoffs, or None if no inputs are available."""
    system = root / protein / membrane
    if not system.is_dir():
        print(f"Missing system: {system}")
        return None
    if not any(is_replica(child) and child.is_dir() for child in system.iterdir()):
        print(f"No replicas: {system}")
        return None
    replicas = replica_directories(system, [])
    # Replica tables
    tables, cutoffs = [], []
    for replica in replicas:
        path = replica / CSV_SUBPATH
        if not path.is_file():
            print(f"Missing CSV: {path}")
            continue
        metadata, table = read_csv(path)
        if table.empty or not set(QUANTITIES).issubset(table.columns):
            raise ValueError(f"{path}: expected nonempty orientation columns")
        # Result table
        table = table[list(QUANTITIES)].astype(float)
        if np.isinf(table.to_numpy()).any():
            raise ValueError(f"{path}: infinite orientation values")
        tables.append(table)
        cutoff = metadata.get("equilibration_time_ns", "not recorded")
        cutoffs.append(f"{replica.name}={cutoff}")
    if not tables:
        return None
    values = {}
    # Quantity processing
    for column in QUANTITIES:
        sample = np.concatenate([table[column].to_numpy() for table in tables])
        sample = sample[np.isfinite(sample)]
        values[column] = (sample + 180) % 360 - 180 if column in CIRCULAR else sample
    pairs = np.concatenate([table[["azimuth_deg", "tilt_deg"]].to_numpy()
                            for table in tables])
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    return {"values": values, "pairs": pairs, "replicas": len(tables), "cutoffs": ", ".join(cutoffs)}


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


def print_statistics(data, title, proteins, groups):
    """Print pooled sample statistics and source counts for each protein/group. Returns None."""
    print(f"\n{title}: pooled saved frames; SD is frame spread, not uncertainty between replicas.")
    for protein in proteins:
        for resolution in groups:
            system = data.get((protein, resolution))
            if system is None:
                print(f"{protein} / {resolution}: no data")
                continue
            print(f"\n{protein} / {resolution}: {system['replicas']} replicas")
            # Quantity statistics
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
def plot_quantity(data, column, proteins=PROTEINS, groups=("AA", "CG"), distribution=True, membrane=None):
    """Plot pooled-frame medians and Tukey boxes, optionally with half-violins."""
    # Angular medians use the shared arc returned by compact_angles, rather than
    # the raw wrapped angles. Printed summary statistics report means instead.
    fig, ax = plt.subplots(figsize=(13, 7), layout="constrained")
    plotted_ranges = []
    colors = dict(COLORS)
    if len(groups) == 1 and membrane is not None:
        colors[groups[0]] = COLORS[membrane]
    keys = [(protein, group) for protein in proteins for group in groups]
    samples = [data[key]["values"][column] if data.get(key) else np.array([])
               for key in keys]
    if column in CIRCULAR:
        # Pooled samples
        samples = compact_angles(samples)
    plotted = dict(zip(keys, samples))
    for position, protein in enumerate(proteins):
        samples = [plotted[(protein, group)] for group in groups]
        for resolution, direction, values in zip(groups, (0,) if len(groups) == 1 else (-1, 1), samples):
            if not len(values):
                ax.text(position + direction * .2, .02, f"{PRETTY_NAMES.get(resolution, resolution)}\nno data",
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
                body.set(facecolor=colors[resolution], edgecolor="black", alpha=.85, linewidth=1.5)
            ax.boxplot(values, positions=[position + direction * .19], widths=.13,
                       patch_artist=True, manage_ticks=False, whis=1.5,
                       boxprops={"facecolor": colors[resolution], "alpha": .5 if distribution else .85, "linewidth": 1.5},
                       medianprops={"color": "black", "linewidth": 2},
                       flierprops={"marker": "o", "markersize": 2, "markerfacecolor": "none",
                                   "markeredgecolor": "black", "alpha": .3})
    if plotted_ranges:
        # Plot limits
        lower = min(bounds[0] for bounds in plotted_ranges)
        upper = max(bounds[1] for bounds in plotted_ranges)
        padding = .05 * (upper - lower) if upper > lower else max(abs(lower) * .05, .05)
        ax.set_ylim(lower - padding, upper + 3*padding)
    ax.set_xticks(range(len(proteins)), [PRETTY_NAMES[p] for p in proteins])
    ax.set_xlim(-.6, len(proteins) - .4)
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
    ax.legend(handles=[Patch(facecolor=colors[name], edgecolor="black",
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
def plot_azimuth_tilt(data, proteins, groups, mode):
    """Return polar joint-probability heatmaps with shared bins and color scale."""
    if mode == "proteins":
        rows, cols = 2, 3
        slots = [(PROTEINS.index(p) // 3, PROTEINS.index(p) % 3, p, groups[0])
                 for p in proteins]
    else:
        rows, cols = len(groups), len(proteins)
        slots = [(r, c, p, g) for r, g in enumerate(groups) for c, p in enumerate(proteins)]
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 5.4 * rows + .5),
                             subplot_kw={"projection": "polar"}, squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(hspace=.14, rect=(0, 0, 1, .96))
    histograms = {}
    for _, _, protein, group in slots:
        system = data.get((protein, group))
        pairs = system["pairs"] if system else np.empty((0, 2))
        histograms[protein, group] = azimuth_tilt_histogram(pairs)
    maximum = max((h[0].max() for h in histograms.values()), default=0.)
    norm = Normalize(0, maximum if maximum > 0 else 1.)
    active = []
    for ax in axes.flat:
        ax.set_visible(False)
    for row, col, protein, group in slots:
        ax = axes[row, col]
        ax.set_visible(True)
        active.append(ax)
        probability, theta, radius = histograms[protein, group]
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
        if mode == "proteins":
            ax.set_title(PRETTY_NAMES[protein], pad=36, fontsize=18)
        if mode in ("resolution", "strain") and col == 0:
            ax.text(-.20, .5, group, transform=ax.transAxes,
                    rotation=90, ha="center", va="center", fontsize=22)
        if not probability.any():
            ax.text(.5, .5, "No paired data", transform=ax.transAxes, ha="center")
    colorbar = fig.colorbar(mesh, ax=active, orientation="horizontal", shrink=.65, pad=.06,
                           aspect=40,
                           format=PercentFormatter(xmax=1.))
    colorbar.set_label("Probability", fontsize=16)
    if mode in ("resolution", "strain"):
        # Finalize the axes layout before centering labels in the inter-row gap.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        for col, protein in enumerate(proteins):
            upper = axes[0, col].get_position()
            lower = axes[1, col].get_position()
            fig.text((upper.x0 + upper.x1) / 2, (upper.y0 + lower.y1) / 2,
                     PRETTY_NAMES[protein], ha="center", va="center", fontsize=18)
    return fig


# Selections and data preparation
def comparison_inputs(args):
    """Validate comparison roots; return ordered group/root/membrane triples and a title."""
    if len(set(args.proteins)) != len(args.proteins):
        raise ValueError("--proteins must not contain duplicates")
    if args.compare == "proteins":
        if args.membrane is None:
            raise ValueError("--membrane is required with --compare proteins")
        if args.distribution:
            raise ValueError("--distribution is not allowed with --compare proteins")
        if (args.aa_dir is None) == (args.cg_dir is None):
            raise ValueError("Protein comparison requires exactly one of --aa-dir or --cg-dir")
        group, root = ("AA", args.aa_dir) if args.aa_dir is not None else ("CG", args.cg_dir)
        inputs = [(group, resolve_input(root), args.membrane)]
        title = f"{PRETTY_NAMES[args.membrane]} — {group}"
    elif args.compare in ("membrane", "membranes"):
        root = args.aa_dir
        if root is None:
            raise ValueError(f"Membrane comparison needs --parent-dir or --aa-dir")
        # Input choices
        inputs = [(membrane, resolve_input(root), membrane) for membrane in MEMBRANES]
        title= f"PM / SV"
    elif args.compare == "resolution":
        if args.membrane is None:
            raise ValueError("--membrane is required with --compare proteins")
        if args.aa_dir is None or args.cg_dir is None:
            raise ValueError("Resolution comparison requires both --aa-dir and --cg-dir")
        # Input choices
        membrane = args.membrane
        inputs = [(name, resolve_input(root), membrane)
                  for name, root in (("AA", args.aa_dir), ("CG", args.cg_dir))]
        title = f"{PRETTY_NAMES[membrane]} — AA / CG"
    else:
        if args.aa_dir is None:
            raise ValueError(f"Membrane comparison needs --parent-dir or --aa-dir")
        if args.membrane is None:
            raise ValueError("--membrane is required with --compare proteins")
        # Input choices
        membrane = args.membrane
        inputs = [(name, resolve_input(root), membrane)
                    for name, root in (("unstrained", args.aa_dir / "unstrained_membrane"),
                                       ("strained", args.aa_dir / "strained_membrane"))]
        title = f"{PRETTY_NAMES[membrane]} — unstrained / strained"
    for _, root, _ in inputs:
        if not root.is_dir():
            raise ValueError(f"Missing input root: {root}")
    return inputs, title


# Workflow and output
def run(args):
    """Load selected systems, print statistics and save orientation comparisons. Returns None."""
    inputs, title = comparison_inputs(args)
    groups = [group for group, _, _ in inputs]
    if args.compare == "proteins":
        args.proteins = [p for p in PROTEINS if p in args.proteins]

    data = {(protein, group): load_system(root, protein, membrane)
            for protein in args.proteins for group, root, membrane in inputs}
    print_statistics(data, title, args.proteins, groups)

    if args.compare == "proteins":
        output_dir = inputs[0][1] / "comparisons" / "orientation"

    elif args.output_dir:
        # Output directory
        output_dir = args.output_dir

    else:
        output_dir = args.aa_dir / "comparisons/orientation" if args.compare in ("membranes","membrane") \
            else OUTPUT[args.compare]

    if not any(data.values()):
        raise ValueError("No orientation CSVs found in the selected systems")

    suffix = (f"_{PRETTY_NAMES[inputs[0][2]].lower()}"
              if args.compare in ("proteins", "resolution", "strain") else "")

    for column in QUANTITIES:
        # Figure layout
        fig = plot_quantity(data, column, args.proteins, groups, args.distribution,
                            membrane=inputs[0][2])
        try:
            save_figure(fig, resolve_input(output_dir) / f"{column.split("_")[0]}{suffix}.png")
        finally:
            plt.close(fig)

    if args.compare in ("resolution", "proteins", "strain"):
        fig = plot_azimuth_tilt(data, args.proteins, groups, args.compare)
        try:
            save_figure(fig, resolve_input(output_dir) / f"azimuth_tilt{suffix}.png")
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