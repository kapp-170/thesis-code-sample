"""Average saved DSSP assignments across replicas and time to write
replica_mean_helicity.csv and residue_helicity_profile.csv."""
# Imports
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES

from analysis_helpers import (system_parser, find_system_dirs as find_input_dirs, make_destination,
                              write_csv as save_csv, uniform_spacing, time_metadata)
from helicity_io import load_replicas

# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    return system_parser(__doc__)


# Mean calculation and statistics
def calculate_replica_mean_helicity(ss_numeric):
    """Return per-frame, per-residue helix fractions averaged over replicas."""
    return np.mean(ss_numeric == 1, axis=0)


def calculate_residue_profile(ss_numeric):
    """Return per-replica residue helicity, equal-replica means and population standard deviations."""
    per_replica = np.mean(ss_numeric == 1, axis=1)
    mean = per_replica.mean(axis=0)
    sd = per_replica.std(axis=0) if len(per_replica) > 1 else np.full(mean.shape, np.nan)
    return per_replica, mean, sd


# Workflow and output
def run(args):
    """Read DSSP replicas and write helicity time-series and residue-profile CSVs. Returns None."""
    if args.output_dir and args.parent_dir:
        raise ValueError("Custom output_dir is not supported for batch analysis")
    input_dirs = find_input_dirs(args.input_dir, args.parent_dir,
                              ["secondary_structure/secondary_structure.csv"], args.system)
    for directory in input_dirs:
        names, times_ns, resids, ss, sources = load_replicas(directory, args.system, truncate=True)
        uniform_spacing(times_ns)
        # Output destination
        destination = make_destination(directory, args.output_dir, SIMULATIONS_ROOT,
                                       ANALYSIS_ROOT, "helicity/residue_helicity")
        metadata = {"script": Path(__file__).name, "system_names": list(names),
                    "n_replicas": len(sources), "replica_names": [p.parents[1].name for p in sources],
                    **time_metadata(times_ns)}

        # Helicity heatmap data
        heatmap = pd.DataFrame(calculate_replica_mean_helicity(ss), columns=resids)
        heatmap.insert(0, "time[ns]", times_ns)
        save_csv(destination / "replica_mean_helicity.csv", metadata, heatmap)

        # Residue profile data
        per_replica, mean, sd = calculate_residue_profile(ss)
        profile = pd.DataFrame({"resid": resids, "mean_helix_probability": mean,
                                "between_replica_sd": sd})
        for name, values in zip(metadata["replica_names"], per_replica):
            profile[name] = values
        save_csv(destination / "residue_helicity_profile.csv", metadata, profile)


# Command-line entry point
if __name__ == "__main__":
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        p.exit(2, f"error: {exc}\n")
