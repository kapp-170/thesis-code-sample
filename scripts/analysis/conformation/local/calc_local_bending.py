"""Measure local Cα bending angles and torsion for four consecutive residues. Write a
conformation CSV containing frame, time and angle values for each replica."""

# Imports
import numpy as np
from MDAnalysis.lib.distances import calc_angles, calc_dihedrals
from conformation_helpers import ca_atoms, run_calculation, main
from analysis_helpers import calculation_parser


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = calculation_parser(__doc__)
    p.add_argument("--resid", type=int, nargs=4, required=True,
                   help="4 consecutive topology residue IDs in N-to-C order")
    return p


# Geometry and calculations
def local_angles(positions):
    """Return two internal angles and one signed torsion in degrees; degenerate values are NaN."""
    a, b, c, d = positions
    angles = np.degrees([calc_angles(a, b, c), calc_angles(b, c, d), calc_dihedrals(a, b, c, d)])
    # Degenerate geometry
    lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    if np.any(lengths[:2] < 1e-8):
        angles[0] = np.nan
    if np.any(lengths[1:] < 1e-8):
        angles[1] = np.nan
    if np.any(lengths < 1e-8):
        angles[2] = np.nan
    return angles


# Selections and data preparation
def prepare(residues, args):
    """Select four consecutive Cα atoms; return the frame evaluator and geometry metadata."""
    ids = args.resid
    if np.any(np.diff(ids) != 1):
        raise ValueError("--resid must contain four consecutive IDs in N-to-C order")
    atoms = ca_atoms(residues, ids)
    labels = [
        f"angle_{ids[0]}_{ids[1]}_{ids[2]}_deg",
        f"angle_{ids[1]}_{ids[2]}_{ids[3]}_deg",
        "torsion_" + "_".join(map(str, ids)) + "_deg"
    ]

    def evaluate():
        """Return the labelled current-frame local angle and torsion values."""
        return dict(zip(labels, local_angles(atoms.positions), strict=True))

    return evaluate, {"local_residues": ids, "atoms": "CA", "straight_internal_angle_deg": 180,
                      "torsion_range_deg": [-180, 180], "undefined_geometry": "empty CSV cell"}


# Workflow and output
def run(args):
    """Calculate configured replicas and write local-bending CSVs. Returns None."""
    run_calculation(
        args,
        "calc_local_bending.py",
        "local_bending_" + "_".join(map(str, args.resid)) + ".csv",
        prepare
    )


# Command-line entry point
if __name__ == "__main__":
    main(parser, run)
