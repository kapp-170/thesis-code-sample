"""Calculate per-frame DSSP secondary structure and write secondary_structure.csv with
numeric coil, helix and sheet assignments."""

# Imports
import argparse
from pathlib import Path
import MDAnalysis as mda
from MDAnalysis.analysis.dssp import DSSP
import numpy as np
import sys
import pandas as pd


# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT
from analysis_helpers import (calculation_parser, resolve_input, require_files, is_replica, find_system_dirs,
                              replica_directories, system_names, make_destination, time_metadata, write_csv as save_csv)


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = calculation_parser(
        __doc__, input_help="Replica directory containing GRO and XTC; relative to project root")
    p.add_argument("--system", choices=["protein", "protein+membrane"], required=True)
    p.add_argument("--output-dir", type=Path, help="Path to output directory, defaults to analysis/path_to_replica_dir")
    p.add_argument("--resolution", type=str.upper, choices=["AA", "CG"], required=True)

    return p


# Data reading and input discovery
def find_input_dirs(input_dir, parent_dir, required_files, system):
    """Validate single-replica or batch inputs and return replica directories."""
    if input_dir:
        directory = resolve_input(input_dir)
        require_files(directory, required_files)
        if not is_replica(directory):
            raise ValueError("Expected an R<number> replica directory")
        return [directory]
    # System discovery
    systems = find_system_dirs(None, parent_dir, required_files, system)
    return [replica for directory in systems
            for replica in replica_directories(directory, required_files)]


# Selections and data preparation
def select_protein(resolution) -> mda.AtomGroup:
    """Return the protein atom-selection string for the requested resolution."""
    selection = "protein" if resolution == "AA" else "not resname POPE DOPS POPC SAP6 SAPI CHOL"
    return selection


# Geometry and calculations
def calculate_secondary_structure(
        universe: mda.Universe,
        equilibration_time: float, step: int,
        resolution: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:

    """Run DSSP on retained frames; return times, residue IDs, numeric assignments and frame IDs."""
    if step < 1:
        raise ValueError("--step must be at least 1")
    if not np.isfinite(equilibration_time) or equilibration_time < 0:
        raise ValueError("--equilibration-time must be finite and nonnegative")

    selection = select_protein(resolution)

    # Equilibration filtering
    trajectory = universe.trajectory
    origin_ns = trajectory[0].time / 1000
    frames = []

    for ts in trajectory[::step]:
        time_ns = ts.time / 1000

        if time_ns - origin_ns >= equilibration_time:
            frames.append(ts.frame)

    if not frames:
        raise ValueError("No frames remain after equilibration exclusion")

    protein = universe.select_atoms(selection)
    if not len(protein):
        raise ValueError("No protein atoms selected")

    dssp = DSSP(protein).run(frames=frames)

    # DSSP arrays
    times_ns = dssp.times / 1000
    resids = dssp.results.resids

    ss_array = dssp.results.dssp_ndarray
    # DSSP state encoding
    ss_numeric = np.argmax(ss_array, axis=2)

    if len(np.unique(resids)) != len(resids):
        raise ValueError("Duplicate residue numbers: select a single protein with unique residue IDs")
    return times_ns, resids, ss_numeric, frames


# File output
def write_csv(
        system_names: tuple,
        times_ns: np.ndarray,
        resids: np.ndarray,
        ss_numeric: np.ndarray,
        output_dir: Path,
        step: int
) -> None:

    """Write metadata and CSV data to the requested destination. Returns None."""
    metadata = {
        "script": Path(__file__).name,
        "system_names": list(system_names),
        **time_metadata(times_ns),
        "step": step,
        "ss_mapping": {"0": "coil", "1": "helix", "2": "sheet"},
    }

    # Output data
    data = pd.DataFrame(ss_numeric, columns=resids)
    data.insert(0, "time[ns]", times_ns)

    csv_path = output_dir / "secondary_structure.csv"
    save_csv(csv_path, metadata, data)


# Workflow and output
def run(args: argparse.Namespace):

    """Read replica trajectories and save numeric DSSP assignment CSVs. Returns None."""
    if args.output_dir and args.parent_dir:
        raise ValueError("custom output_dir is not supported for batch analysis")
    required_files = [args.gro, args.xtc]
    input_dirs = find_input_dirs(args.input_dir, args.parent_dir, required_files, args.system)

    for input_dir in input_dirs:
        # Output directory
        output_dir = make_destination(input_dir, args.output_dir, SIMULATIONS_ROOT,
                                      ANALYSIS_ROOT, "secondary_structure")

        # Trajectory analysis
        top =  input_dir / args.gro
        trj =  input_dir / args.xtc
        u = mda.Universe(
            top,
            trj,
        )
        # Times in ns
        times_ns, resids, ss_numeric, frames = calculate_secondary_structure(
            u,
            args.equilibration_time,
            args.step,
            args.resolution,
        )

        names = (*system_names(input_dir.parent, args.system), input_dir.name)

        # CSV output
        write_csv(
            names,
            times_ns, resids, ss_numeric,
            output_dir, args.step
        )


# Command-line entry point
if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(2, f"error: {exc}\n")
