"""Measure the internal angle between two Cα helix-segment axes. Write a conformation CSV
containing replica bending angles and PCA quality values."""

# Imports
import numpy as np
from analysis.conformation.conformation_helpers import ca_atoms, run_calculation, main
from analysis_helpers import calculation_parser


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = calculation_parser(__doc__)
    p.add_argument("--segment-1", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"),
                   help="Inclusive residue range of the N-terminal straight segment")
    p.add_argument("--segment-2", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"),
                   help="Inclusive residue range of the C-terminal straight segment")
    return p


# Geometry and calculations
def principal_axis(positions):
    """Return the N-to-C PCA axis and its explained-variance fraction; undefined axes are NaN."""
    centered = positions - positions.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    variance = singular ** 2
    if variance.sum() <= 1e-12:
        return np.full(3, np.nan), np.nan
    quality = variance[0] / variance.sum()  # TODO: PCA quality definition
    # N-to-C direction
    direction = np.dot(vectors[0], positions[-1] - positions[0])
    if abs(direction) < 1e-8 or np.isclose(variance[0], variance[1], rtol=1e-6):
        return np.full(3, np.nan), quality
    return vectors[0] * np.sign(direction), quality


def helix_angle(first, second):
    """Return the internal angle in degrees and both PCA quality values as a dictionary."""
    axis1, quality1 = principal_axis(first)
    axis2, quality2 = principal_axis(second)
    angle = 180 - np.degrees(np.arccos(np.clip(np.dot(axis1, axis2), -1, 1)))
    return {"helix_internal_angle_deg": angle,
            "axis_1_quality": quality1,
            "axis_2_quality": quality2}


# Selections and data preparation
def prepare(residues, args):
    """Validate and select two helix segments; return the frame evaluator and geometry metadata."""
    for start, stop in (args.segment_1, args.segment_2):
        if stop - start < 3:
            raise ValueError("Each PCA segment must contain at least four consecutive residues")
    if args.segment_1[1] >= args.segment_2[0]:
        raise ValueError("Segments must be nonoverlapping and ordered N-to-C")
    atoms = [ca_atoms(residues, range(start, stop + 1))
             for start, stop in (args.segment_1, args.segment_2)]

    def evaluate():
        """Return current-frame segment bending and PCA quality values as a dictionary."""
        return helix_angle(atoms[0].positions.astype(float), atoms[1].positions.astype(float))

    return evaluate, {"segment_1": args.segment_1, "segment_2": args.segment_2,
                      "atoms": "CA", "straight_internal_angle_deg": 180,
                      "method": "per-frame spatial PCA, axes oriented N-to-C",
                      "undefined_geometry": "empty CSV cell; no quality threshold applied"}


# Workflow and output
def run(args):
    """Calculate configured replicas and write segment-bending CSVs. Returns None."""
    run_calculation(
        args,
        "calc_helix_bending.py",
        f"helix_bending_{args.segment_1[1]}_{args.segment_2[0]}.csv",
        prepare
    )


# Command-line entry point
if __name__ == "__main__":
    main(parser, run)
