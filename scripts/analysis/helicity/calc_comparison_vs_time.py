"""Average saved DSSP helicity over residues and replicas to write helicity_comparison.csv
for comparisons between systems."""

# Imports
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import sys
# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES

from analysis_helpers import (
    find_system_dirs as find_input_dirs,
    time_metadata,
    make_destination,
    write_csv as save_csv,
)
from helicity_io import load_replicas


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent-dir", type=Path, required=True, help="Parent containing protein directories; relative to project root")
    p.add_argument("--system", choices=["protein", "protein+membrane"], default="protein")
    return p


# Mean calculation and statistics
def calculate_protein_helicity(ss_numeric: np.ndarray):
    """Return per-frame helicity percentages averaged over residues and replicas."""
    helicity_replicas = np.mean(ss_numeric == 1, axis=2)
    mean = 100 * np.mean(helicity_replicas, axis=0)
    return mean


# File output
def write_csv(data: pd.DataFrame, systems: list, output_dir: Path):
    """Write metadata and CSV data to the requested destination. Returns None."""
    metadata = {"script": Path(__file__).name, "systems": systems}
    csv_path = output_dir / "helicity_comparison.csv"
    save_csv(csv_path, metadata, data)


# Workflow and output
def run(args: argparse.Namespace):
    """Combine system helicity means into one comparison CSV. Returns None."""
    required_files = [Path("secondary_structure/secondary_structure.csv")]
    input_dirs = find_input_dirs(None, args.parent_dir, required_files, args.system)
    tables, systems = [], []
    for input_dir in input_dirs:
        names, times_ns, resids, ss_numeric, csv_paths = load_replicas(input_dir, args.system, truncate=True)
        mean = calculate_protein_helicity(ss_numeric)
        tables.append(pd.DataFrame({
            "protein": names[0], "membrane": names[1] if len(names) == 2 else "",
            "time[ns]": times_ns, "mean_helicity[%]": mean
        }))
        systems.append({"system_names": list(names),
                        "replica_names": [path.parents[1].name for path in csv_paths],
                        **time_metadata(times_ns)})
    input_dir = (PROJECT_ROOT / args.parent_dir.expanduser()).resolve()
    output_dir = make_destination(input_dir, None, SIMULATIONS_ROOT, ANALYSIS_ROOT, "comparisons/helicity")
    write_csv(pd.concat(tables, ignore_index=True), systems, output_dir)


# Command-line entry point
if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        p.exit(2, f"error: {exc}\n")
