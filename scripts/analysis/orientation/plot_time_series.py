"""Plot saved replica insertion-depth and orientation traces with optional running
averages. Write a per-system orientation_helix.png."""

# Imports
import argparse
from pathlib import Path
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script")

from analysis_helpers import (read_csv, replica_directories, find_system_dirs,
                              safe_output_path, save_figure, running_average)


CSV_SUBPATH = Path("orientation") / "orientation.csv"
QUANTITIES = {
    "insertion_depth_nm": "Insertion depth [nm]",
    "tilt_deg": "Tilt [°]",
    "azimuth_deg": "Azimuth [°]",
    # "Membrane roll [°]",
}


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path,
                        help="Protein/membrane directory containing R<number> replicas")
    inputs.add_argument("--parent-dir", type=Path,
                        help="Parent containing the configured protein folders")
    window = p.add_mutually_exclusive_group()
    window.add_argument("--window", type=int, default=50,
                        help="Saved frames per averaging window (default: 50; 1 for raw values)")
    window.add_argument("--window-ns", type=float,
                        help="Requested smoothing duration in ns; requires regular sampling")
    return p


# Data reading and input discovery
def load_replicas(parent):
    """Validate saved orientation CSVs; return replica tables and an equilibration caption."""
    records, cutoffs = {}, []
    for replica in replica_directories(parent, [CSV_SUBPATH]):
        metadata, table = read_csv(replica / CSV_SUBPATH)
        missing = {"frame", "time_ns", *QUANTITIES} - set(table.columns)
        if missing:
            raise ValueError(f"{replica.name}: missing CSV columns: {', '.join(sorted(missing))}")
        # Result table
        table = table[["frame", "time_ns", *QUANTITIES]].astype(float)
        frames = table.frame.to_numpy()
        if (not np.isfinite(frames).all() or np.any(frames < 0)
                or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) <= 0)):
            raise ValueError(f"{replica.name}: frames must be nonnegative, integral and increasing")
        step = metadata.get("step", 1)
        if not isinstance(step, int) or isinstance(step, bool) or step < 1:
            raise ValueError(f"{replica.name}: sampling step must be a positive integer")
        table.attrs["step"] = step
        times = table.time_ns.to_numpy()
        if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"{replica.name}: timestamps must be nonempty, finite and increasing")
        if np.isinf(table[list(QUANTITIES)].to_numpy()).any():
            raise ValueError(f"{replica.name}: geometric quantities must not contain infinity")
        records[replica.name] = table
        # Equilibration cutoff
        cutoff = metadata.get("equilibration_time_ns")
        cutoffs.append(f"{replica.name}: {cutoff:g} ns" if cutoff is not None
                       else f"{replica.name}: not recorded")
    return records, "Elapsed equilibration excluded — " + "; ".join(cutoffs)


# Plotting and figure formatting
def padded_limits(records, column):
    """Return finite-data limits with 10% padding or a finite empty-data fallback."""
    values = np.concatenate([table[column].to_numpy() for table in records.values()])
    values = values[np.isfinite(values)]
    if not values.size:
        return -0.1, 0.1
    low, high = values.min(), values.max()
    padding = 0.1 * (high - low) if high > low else 0.1 * (abs(low) or 1)
    return low - padding, high + padding


# Mean calculation and statistics
def smooth_records(records, window=50, window_ns=None):
    """Return smoothed replica DataFrames and a window description; angular means are circular."""
    smoothed, descriptions = {}, []
    for replica, table in records.items():
        times = table.time_ns.to_numpy()
        frame_steps = np.diff(table.frame.to_numpy())
        step = table.attrs.get("step", 1)
        # Normalize elapsed time by frame spacing so missing frames do not
        # inflate the sampling interval or invalidate --window-ns.
        intervals = np.diff(times) / frame_steps * step
        dt = float(np.median(intervals)) if intervals.size else None
        count = window
        if window_ns is not None:
            if not np.isfinite(window_ns) or window_ns <= 0:
                raise ValueError(f"{replica}: --window-ns must be positive and finite")
            if dt is None or not np.allclose(intervals, dt, rtol=1e-5, atol=1e-8):
                raise ValueError(f"{replica}: --window-ns requires regular sampling")
            count = max(1, int(np.floor(window_ns / dt + .5)))
        if count < 1:
            raise ValueError(f"{replica}: running-average window must be positive")
        duration = f"{count * dt:g} ns (N × median Δt)" if dt is not None else "duration unavailable"
        description = f"{count} frames, {duration}"
        segments = np.split(np.arange(len(table)), np.flatnonzero(frame_steps != step) + 1)
        parts = []
        for indices in segments:
            if len(indices) < count:
                continue
            segment_times = times[indices]
            result = {}
            for column in QUANTITIES:
                values = table[column].to_numpy()[indices]
                if count == 1:
                    centers, average = segment_times.copy(), values.copy()
                elif column in ("azimuth_deg", "membrane_roll_deg"):
                    # Circular averaging
                    radians = np.deg2rad(values)
                    centers, sine = running_average(segment_times, np.sin(radians), count)
                    _, cosine = running_average(segment_times, np.cos(radians), count)
                    average = (np.degrees(np.arctan2(sine, cosine)) + 180) % 360 - 180
                    average[np.hypot(sine, cosine) < 1e-12] = np.nan
                else:
                    centers, average = running_average(segment_times, values, count)
                result[column] = average
            if parts:
                parts.append(pd.DataFrame({key: [np.nan] for key in ["time_ns", *QUANTITIES]}))
            parts.append(pd.DataFrame({"time_ns": centers, **result}))
        smoothed[replica] = (pd.concat(parts, ignore_index=True) if parts else
                             pd.DataFrame(columns=["time_ns", *QUANTITIES], dtype=float))
        descriptions.append(f"{replica}: {description}")
    # Window description
    requested = f" Requested duration: {window_ns:g} ns." if window_ns is not None else ""
    note = ("Running average — " + "; ".join(descriptions) + "." + requested
            + " Full windows within continuous frame segments at mean timestamps;"
            + " azimuth/roll use circular means.")
    return smoothed, note


# Plotting and figure formatting
def plot_orientation(records, title, caption, time_range=None):
    """Return a three-panel figure overlaying replica depth, tilt and azimuth traces."""
    if time_range is None:
        time_range = (min(table.time_ns.min() for table in records.values()),
                      max(table.time_ns.max() for table in records.values()))
    if time_range[0] == time_range[1]:
        # Single-time limits
        time_range = (time_range[0] - 0.5, time_range[1] + 0.5)
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True, layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for ax, (column, label) in zip(axes, QUANTITIES.items()):
        for index, (replica, table) in enumerate(records.items()):
            x = table.time_ns.to_numpy()
            y = table[column].to_numpy()
            # Angular wrap gaps
            if column in ("azimuth_deg", "membrane_roll_deg"):
                breaks = np.flatnonzero(np.abs(np.diff(y)) > 180) + 1
                x, y = np.insert(x, breaks, np.nan), np.insert(y, breaks, np.nan)
            ax.plot(x, y, label=replica, marker="o", markersize=0.5, color=colors[index % len(colors)], linewidth=0)
        ax.set_ylabel(label, fontsize=16)
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.2)
        # Legend
        ax.legend(loc="best", ncol=len(records), fontsize=12)
        ax.set_xlim(*time_range)
        if column in ("azimuth_deg", "membrane_roll_deg"):
            ax.set_ylim(-180, 180)
        else:
            ax.set_ylim(*padded_limits(records, column))
    axes[-1].set_xlabel("Time [ns]", fontsize=16)
    fig.suptitle(f"{title} — straight-helix orientation", fontsize=18)
    caption += "\nAngular lines break at ±180°; undefined values/windows are gaps."
    fig.supxlabel("\n".join(textwrap.fill(line, 135) for line in caption.splitlines()), fontsize=10)
    return fig


def plot_system(args, parent):
    """Load, smooth and save one system's orientation time-series figure. Returns None."""
    output = safe_output_path(parent / "orientation" / "orientation_helix.png")
    records, caption = load_replicas(parent)
    time_range = (min(table.time_ns.min() for table in records.values()),
                  max(table.time_ns.max() for table in records.values()))
    records, smoothing_note = smooth_records(records, args.window, args.window_ns)
    caption += "\nAbsolute signed angles from CSV; no initial-angle subtraction.\n" + smoothing_note
    fig = plot_orientation(records, f"{parent.parent.name} / {parent.name}", caption, time_range)
    try:
        save_figure(fig, output)
    finally:
        plt.close(fig)


# Workflow and output
def run(args):
    """Validate system CSVs and save each orientation time-series figure. Returns None."""
    systems = find_system_dirs(args.input_dir, args.parent_dir, [CSV_SUBPATH], "protein+membrane")
    for system in systems:
        safe_output_path(system / "orientation" / "orientation_helix.png")
    for system in systems:
        plot_system(args, system)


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
