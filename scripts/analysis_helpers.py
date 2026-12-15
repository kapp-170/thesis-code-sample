"""Provide shared input discovery, CSV metadata, smoothing and output helpers for analyses.
Calling the output helpers writes CSV tables or figure files."""

# Imports
from pathlib import Path
import json
import argparse
import re
import numpy as np
import pandas as pd
from project_paths import PROJECT_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES


# Net charges from the project CHARMM36m/Martini topologies. Tuple order
# breaks charge ties consistently; AA/CG cholesterol and PIP2 names stay adjacent.
LIPID_CHARGES = {'POPC': 0, 'POPE': 0, 'CHL1': 0, 'CHOL': 0,
                'DOPS': -1, 'SAPI': -1, 'SAPI2': -4, 'SAPI24': -4, 'SAP6': -4}


# Selections and data preparation
def ordered_lipids(species):
    """Order lipid labels from neutral to most negative, with fixed charge ties."""
    # Unknown species require an explicit charge assignment rather than silently
    # assuming neutrality. Labels are preserved, including topology aliases.
    species = list(species)
    unknown = set(species) - LIPID_CHARGES.keys()
    if unknown:
        raise ValueError(f'Assign net charges in LIPID_CHARGES for: {sorted(unknown)}')
    rank = {name: i for i, name in enumerate(LIPID_CHARGES)}
    return sorted(species, key=lambda name: (-LIPID_CHARGES[name], rank[name]))


# Data reading and input discovery
def resolve_input(path):
    """Resolve a path relative to the project root; return the absolute Path."""
    return (PROJECT_ROOT / Path(path).expanduser()).resolve()


# Input validation
def is_replica(path):
    """Check the R<number> naming convention; return a boolean."""
    return re.fullmatch(r"R[1-9][0-9]*", path.name) is not None


def require_files(directory, required_files):
    """Validate a directory and required files, raising on missing inputs. Returns None."""
    if not directory.is_dir():
        raise ValueError(f"\nMissing expected directory: {directory}")
    missing = [str(directory / name) for name in required_files
               if not (directory / name).is_file()]
    if missing:
        raise ValueError("\nMissing required files: " + ", ".join(missing))


# Data reading and input discovery
def replica_directories(system_dir, required_files):
    """Validate replica inputs and return directories sorted by replica number."""
    require_files(system_dir, [])
    replicas = sorted((p for p in system_dir.iterdir() if is_replica(p)),
                      key=lambda p: int(p.name[1:]))
    if not replicas:
        raise ValueError(f"\nNo R<number> replicas found: {system_dir}")
    for replica in replicas:
        require_files(replica, required_files)
    return replicas


def find_system_dirs(input_dir, parent_dir, required_files, system, *, replica_files=True):
    """Validate configured inputs and return system directories."""
    if input_dir:
        directories = [resolve_input(input_dir)]
    elif parent_dir:
        parent = resolve_input(parent_dir)
        directories = ([parent / protein for protein in PROTEINS] if system == "protein"
                       else [parent / protein / membrane
                             for protein in PROTEINS for membrane in MEMBRANES])
    else:
        raise ValueError("\nProvide --input-dir or --parent-dir")
    # System processing
    for directory in directories:
        if replica_files:
            replica_directories(directory, required_files)
        else:
            require_files(directory, required_files)
    return directories


# Geometry and calculations
def system_names(directory, system):
    """Return the protein name tuple, optionally including the membrane name."""
    return (directory.name,) if system == "protein" else (directory.parent.name, directory.name)


# Input validation
def safe_output_path(path, simulations_root=None):
    """Reject simulation output paths and return the resolved output Path."""
    path = Path(path).expanduser().resolve()
    roots = [SIMULATIONS_ROOT.resolve()]
    if simulations_root is not None:
        roots.append(Path(simulations_root).resolve())
    if any(path.is_relative_to(root) for root in roots):
        raise ValueError("\nSimulation directories are read-only; choose an analysis output path")
    return path


# Output paths and provenance
def make_destination(input_dir, output_dir, simulations_root, analysis_root, analysis_name):
    """Create and return the analysis destination, preserving the input hierarchy."""
    input_dir = Path(input_dir).resolve()
    simulations_root = Path(simulations_root).resolve()
    analysis_root = Path(analysis_root).resolve()
    if output_dir:
        destination = Path(output_dir).expanduser().resolve()
    elif input_dir.is_relative_to(simulations_root):
        # Output destination
        destination = analysis_root / input_dir.relative_to(simulations_root)
    elif input_dir.is_relative_to(analysis_root):
        destination = input_dir
    else:
        raise ValueError("\nChoose input_dir under simulations/ or analysis/, or provide output_dir")
    destination = safe_output_path(destination / analysis_name, simulations_root)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


# Data reading and input discovery
def read_csv_metadata(handle):
    """Read commented JSON and return metadata, leaving the handle at CSV data."""
    lines = []
    while True:
        position = handle.tell()
        line = handle.readline()
        if line.startswith("#"):
            lines.append(line.removeprefix("#").removeprefix(" "))
        elif line.strip():
            handle.seek(position)
            break
        elif not line:
            break
    return json.loads("".join(lines))


def read_csv(path, **kwargs):
    """Read a metadata-bearing CSV; return the metadata dictionary and DataFrame."""
    with Path(path).open(encoding="utf-8") as handle:
        metadata = read_csv_metadata(handle)
        data = pd.read_csv(handle, **kwargs)
    return metadata, data


# File output
def write_csv(path, metadata, data, *, float_format=None):
    """Write metadata and CSV data to the requested destination. Returns None."""
    path = safe_output_path(path)
    header = json.dumps(metadata, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for line in header.splitlines():
            handle.write("# " + line + "\n")
        handle.write("\n\n")
        data.to_csv(handle, index=False, float_format=float_format)
    print(f"\nCSV saved to: {path}")


def save_figure(fig, path):
    """Save a 300-dpi figure outside simulations/. Returns None."""
    path = safe_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    print(f"\nFigure saved to: {path}")


# Output paths and provenance
def time_metadata(times):
    """Return start time, stop time and sample count from timestamps in ns."""
    return {"analysed_start_ns": float(times[0]),
            "analysed_stop_ns": float(times[-1]),
            "n_frames": len(times)}


# Geometry and calculations
def uniform_spacing(times):
    """Validate increasing, evenly spaced timestamps; return their spacing."""
    if len(times) < 2:
        raise ValueError("\nAt least two frames are required")
    intervals = np.diff(times)
    if (not np.all(np.isfinite(times)) or np.any(intervals <= 0)
            or not np.allclose(intervals, intervals[0], rtol=1e-6, atol=1e-8)):
        raise ValueError("\nExpected evenly spaced, increasing timestamps")
    return float(intervals[0])


def calculation_parser(
        description,
        *,
        input_help="System directory containing replicas, e.g. wt_cpx/plasma_membrane"):
    """Build and return a parser for trajectory paths, equilibration and stride."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path,
                        help=input_help)
    inputs.add_argument("--parent-dir", type=Path,
                        help="Set directory containing protein/membrane/replica directories for batch analysis")
    p.add_argument("--gro", type=Path, default=Path("no_pbc_solv.gro"), help="GRO filename")
    p.add_argument("--xtc", type=Path, default=Path("no_pbc_solv.xtc"), help="XTC filename")
    p.add_argument("--equilibration-time", type=float, default=100,
                   help="Elapsed ns to exclude from each trajectory's beginning; inclusive cutoff")
    p.add_argument("--step", type=int, default=1, help="Frame stride, starting at original frame 0")
    return p


def system_parser(description):
    """Build and return a parser for system CSV inputs and output paths."""
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path, help="System directory containing replicas; relative to project root")
    inputs.add_argument("--parent-dir", type=Path, help="Parent containing protein directories; relative to project root")
    p.add_argument("--system", choices=["protein", "protein+membrane"], required=True)
    p.add_argument("--output-dir", type=Path, help="Output base directory; supported for single-system analysis only")
    return p


# Mean calculation and statistics
def running_average(x, y, window):
    """Return averaged timestamps and values for complete moving windows."""
    if window < 1 or window > len(y):
        raise ValueError("Running-average window must be between 1 and the series length")
    y_smooth = np.convolve(y, np.ones(window) / window, mode="valid")
    x_smooth = np.convolve(x, np.ones(window) / window, mode="valid")
    return x_smooth, y_smooth


def smoothing_window(times, window, window_ns):
    """Resolve a smoothing window; return its frame count and duration description."""
    if window_ns is not None and (not np.isfinite(window_ns) or window_ns <= 0):
        raise ValueError('--window-ns must be positive and finite')
    steps = np.diff(times)
    if steps.size and (not np.isfinite(steps).all() or np.any(steps <= 0)):
        raise ValueError('Smoothing timestamps must increase and be finite')
    dt = float(np.median(steps)) if steps.size else None
    if window_ns is not None:
        if dt is None or not np.allclose(steps, dt, rtol=1e-5, atol=1e-8):
            raise ValueError('--window-ns requires regularly spaced matched frames; use --window instead')
        # Smoothing window
        window = max(1, int(np.floor(window_ns / dt + .5)))
    if window < 1 or window > len(times):
        raise ValueError(f'Running-average window must be between 1 and {len(times)} matched frames')
    duration = f'{window * dt:g} ns (N × median Δt)' if dt is not None else 'duration unavailable'
    return window, f'{window} frames, {duration}'
