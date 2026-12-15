"""Read and validate saved DSSP results, aligning replica timestamps and residue identities
for helicity analyses. This helper module does not write files."""
# Imports
import sys
from pathlib import Path
import numpy as np
import pandas as pd
# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("\nCannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES

from analysis_helpers import read_csv, read_csv_metadata, replica_directories, system_names as find_system_names

# Data reading and input discovery
def load_secondary_structure(csv_path: Path):
    """Validate DSSP data; return system names, times in ns, residue IDs and assignment arrays."""
    metadata, data = read_csv(csv_path)
    times_ns = data["time[ns]"].to_numpy(dtype=float)
    resids = data.columns[1:].to_numpy(dtype=int)
    ss_numeric = data.iloc[:, 1:].to_numpy(dtype=float)
    if not len(times_ns) or not len(resids):
        raise ValueError(f"\nEmpty secondary structure: {csv_path}")
    if not np.all(np.isfinite(times_ns)) or np.any(np.diff(times_ns) <= 0):
        raise ValueError(f"\nTimestamps must be finite and increasing: {csv_path}")
    if len(np.unique(resids)) != len(resids) or not np.all(np.isin(ss_numeric, [0, 1, 2])):
        raise ValueError(f"\nInvalid residue IDs or DSSP assignments: {csv_path}")
    if metadata.get("ss_mapping") != {"0": "coil", "1": "helix", "2": "sheet"}:
        raise ValueError(f"\nExpected DSSP mapping 0=coil, 1=helix, 2=sheet: {csv_path}")
    return tuple(metadata["system_names"]), times_ns, resids, ss_numeric


def load_replicas(input_dir: Path, system: str, truncate=False):
    """Align DSSP replicas; return names, times, residue IDs, stacked assignments and source paths."""
    system_names = find_system_names(input_dir, system)
    csv_paths = [path / "secondary_structure/secondary_structure.csv"
                 for path in replica_directories(input_dir, ["secondary_structure/secondary_structure.csv"])]
    replicas = [load_secondary_structure(path) for path in csv_paths]
    times_ns, resids = replicas[0][1:3]
    n_frames = min(len(replica[1]) for replica in replicas) if truncate else len(times_ns)
    # Times in ns
    times_ns = times_ns[:n_frames]
    for path, (names, times, residues, _) in zip(csv_paths, replicas):
        if names != (*system_names, path.parents[1].name):
            raise ValueError(f"\nSystem metadata does not match directory: {path}")
        if not np.array_equal(resids, residues):
            raise ValueError(f"\nReplica residue axes do not match: {path}")
        if len(times[:n_frames]) != len(times_ns) or (not truncate and len(times) != n_frames) or not np.allclose(times[:n_frames], times_ns, rtol=0, atol=1e-8):
            raise ValueError(f"\nReplica time axes do not match: {path}")
    if truncate and any(len(replica[1]) != n_frames for replica in replicas):
        print(f"\nShortened replicas to common prefix ending at {times_ns[-1]} ns")
    print(f"\nUsing {len(replicas)} replicas")
    ss_numeric = np.stack([replica[3][:n_frames] for replica in replicas])
    return system_names, times_ns, resids, ss_numeric, csv_paths
