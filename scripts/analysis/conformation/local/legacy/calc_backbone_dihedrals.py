"""Calculate backbone phi and psi angles for each replica. Write the angles in degrees to
backbone_dihedrals.csv."""

# Imports
import numpy as np
from MDAnalysis.lib.distances import calc_dihedrals
from analysis.conformation.conformation_helpers import run_calculation, main
from analysis_helpers import calculation_parser


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    return calculation_parser(__doc__)


# Selections and data preparation
def prepare(residues, args):
    """Prepare backbone atom quartets; return the frame evaluator and angle metadata."""
    groups, labels, undefined = [], [], []
    for residue in residues:
        for name, selection in (("phi", residue.phi_selection()), ("psi", residue.psi_selection())):
            label = f"res{residue.resid}_{name}_deg"
            labels.append(label)

            # Terminal selections
            if selection is None:
                undefined.append(label)
                groups.append(None)
            else:
                groups.append(selection)
    valid = [group for group in groups if group is not None]
    if not valid:
        raise ValueError("No backbone dihedrals available; check all-atom selection and atom names")
    # Atom indices
    indices = np.array([group.indices for group in valid])

    def evaluate():
        # Dihedral evaluation
        """Return current-frame phi/psi values in degrees, with NaNs for unavailable quartets."""
        positions = residues.universe.atoms.positions[indices]
        angles = iter(np.degrees(calc_dihedrals(
            positions[:, 0], positions[:, 1], positions[:, 2], positions[:, 3])))

        return {label: np.nan if group is None else next(angles)
                for label, group in zip(labels, groups)}

    return evaluate, {"undefined_columns": undefined, "angle_range_deg": [-180, 180],
                      "phi_atoms": "C-N-CA-C", "psi_atoms": "N-CA-C-N",
                      "undefined_geometry": "empty CSV cell"}


# Workflow and output
def run(args):
    """Calculate configured replicas and write backbone-dihedral CSVs. Returns None."""
    run_calculation(args, "calc_backbone_dihedrals.py", "backbone_dihedrals.csv", prepare)


# Command-line entry point
if __name__ == "__main__":
    main(parser, run)
