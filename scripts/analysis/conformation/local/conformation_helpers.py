"""Provide atom selection and frame evaluation for conformation analyses. The calculation
helper writes replica geometry and metadata to conformation CSVs."""

# Imports
from pathlib import Path
import sys

import MDAnalysis as mda
import numpy as np
import pandas as pd

# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script")

from analysis_helpers import (find_system_dirs, replica_directories,
                              system_names, time_metadata, write_csv)


# Selections and data preparation
def ca_atoms(residues, ids):
    """Return one Cα atom per requested residue, preserving residue order."""
    atoms = []
    for resid in ids:
        ca = residues.atoms.select_atoms(f"resid {resid} and name CA")
        if len(ca) != 1:
            raise ValueError(f"Residue {resid} must have exactly one CA atom")
        atoms.append(ca[0].index)
    return residues.universe.atoms[atoms]


# Geometry and calculations
def calculate_frames(universe, args, evaluate):
    """Evaluate retained trajectory frames; return frame/time/value rows as a DataFrame."""
    origin = universe.trajectory[0].time / 1000
    rows = []
    for ts in universe.trajectory[::args.step]:
        time = ts.time / 1000
        if time - origin >= args.equilibration_time:
            rows.append({"frame": ts.frame, "time_ns": time, **evaluate()})
    if not rows:
        raise ValueError("No frames remain after equilibration exclusion")
    return pd.DataFrame(rows)


# Workflow and output
def run_calculation(args, script, output_name, prepare):
    """Calculate configured replicas and write conformation CSVs. Returns None."""
    if args.step < 1 or not np.isfinite(args.equilibration_time) or args.equilibration_time < 0:
        raise ValueError("--step must be positive and --equilibration-time finite and nonnegative")

    # Input discovery
    required = [args.gro, args.xtc]
    systems = find_system_dirs(args.input_dir, args.parent_dir, required, "protein+membrane")

    # Replica calculations
    for system in systems:
        directories = replica_directories(system, required)
        tables, replicas = [], {}
        for replica in directories:
            universe = mda.Universe(replica / args.gro, replica / args.xtc)
            try:
                residues = universe.select_atoms("protein").residues
                evaluate, details = prepare(residues, args)
                # Result table
                table = calculate_frames(universe, args, evaluate)
                replicas[replica.name] = {
                    **time_metadata(table.time_ns.to_numpy())
                }
                tables.append(table.add_prefix(replica.name + "_"))
            finally:
                universe.trajectory.close()

        # CSV output
        destination = system / "conformation"
        metadata = {"script": script, "system_names": list(system_names(system, "protein+membrane")),
                    "step": args.step, "equilibration_time_ns": args.equilibration_time,
                    "angle_unit": "degree", "replicas": replicas, **details}
        path = destination / output_name
        write_csv(path, metadata, pd.concat(tables, axis=1))


def main(parser, run):
    """Parse arguments and run the workflow, reporting CLI errors. Returns None."""
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(2, f"error: {exc}\n")
