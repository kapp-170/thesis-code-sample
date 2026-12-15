"""Align cluster-selected peptide structures to a shared backbone reference for
visualization. Write multiframe straight_aligned.pdb and bent_aligned.pdb files."""


import sys
import argparse
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.analysis import align

from filter_clusters import filter_clusters
from cluster_contacts_helpers import finish

# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script")

from analysis_helpers import require_files, safe_output_path, resolve_input


ALIGNMENT_REF = "backbone and (resid 3 to 16)"
CONFORMATIONS = ("straight", "bent")


# Command-line configuration
def parser():
    """Build the parser for cluster-alignment structure, trajectory and membership paths."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, required=True, help='One protein/membrane directory')
    p.add_argument('--gro', type=Path, default=Path('R1/no_memb.gro'), help="Path to gro file; relative to input-dir")
    p.add_argument('--xtc', type=Path, default=Path('combined_protein_only.xtc'),
                   help="Path to xtc file; relative to input-dir")
    p.add_argument('--ndx', type=Path, default=Path('conformation/cluster/cutoff_0.1/cluster_frames.ndx'),
                   help="Path to cluster_frames.ndx file; relative to input-dir")
    return p


# Workflow and output
def run(args):
    """Align selected cluster frames and write one multiframe PDB per conformation."""
    args.input_dir = resolve_input(args.input_dir)
    require_files(args.input_dir, [args.gro, args.xtc, args.ndx])

    # Read membership before opening the large trajectory.
    conformation_frames = filter_clusters(
        args.input_dir, args.ndx, n_clusters=2, straight_clusters=[1], bent_clusters=[2])

    outputs = []
    for name, frames in zip(CONFORMATIONS, conformation_frames):
        if not len(frames):
            raise ValueError(f"No frames assigned to {name}")

        output = args.input_dir / "conformation" / "cluster" / name / f"{name}_aligned.pdb"
        outputs.append(safe_output_path(output))

    u = mda.Universe(args.input_dir / args.gro, args.input_dir / args.xtc)

    u.trajectory[conformation_frames[0][0]]
    ref = mda.Merge(u.atoms)
    try:
        for frames, output in zip(conformation_frames, outputs):
            with mda.Writer(str(output), u.atoms.n_atoms, multiframe=True) as W:
                for ts in u.trajectory[frames]:
                    align.alignto(u, ref, select=ALIGNMENT_REF)
                    W.write(u.atoms)
    finally:
        # Both conformations share this trajectory.
        u.trajectory.close()


if __name__ == "__main__":
    p = parser()
    finish(p, run)
