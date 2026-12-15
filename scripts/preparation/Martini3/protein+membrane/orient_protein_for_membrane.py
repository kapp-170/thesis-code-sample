"""Orient a protein helix along +x and place its hydrophobic face toward or away from the
membrane. Write the oriented protein PDB or membrane-system GRO structure."""

import MDAnalysis as mda
from MDAnalysis.analysis.dssp import DSSP
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path


# ------------------------------------
# INPUTS
# ------------------------------------

PATH = Path(
    "~/SDS_Lena_Kapp/sd24k001/guest/Lena/complexin_membrane_binding/molecules/CHARMM36m/protein+membrane"
).expanduser()

orient_hydrophobic_face_toward_membrane = False
membrane_included_in_system = False

# Select protein
protein_names = [
    "wt_cpx",
    "v4e_cpx",
    "a8e_cpx",
    "amphi",
    "endo",
    "epsin"
]

hydrophobic_residues_list = [
    [5, 12, 16],
    [2,5,8,9,12,16,19],
    [2,5,9,12,19],
    [2,13,20],
    [3,6,10,13,17],
    [6,10]
]

#protein_idx = int(input("Enter the protein index (0-5):"))
protein_idx = 3
protein_name = protein_names[protein_idx]
file = PATH / f"{protein_name}_oriented.pdb"
hydrophobic_residues = hydrophobic_residues_list[protein_idx]


# Select membrane
if membrane_included_in_system:
    membrane_dir_names = [
        "plasma_membrane",
        "synaptic_vesicle",
    ]
    membrane_idx = 1
    membrane_name = membrane_dir_names[membrane_idx]
    file = PATH / protein_name / membrane_name / "input.gro"

# ------------------------------------
# LOAD PROTEIN
# ------------------------------------

u = mda.Universe(file)
# print(np.unique(u.atoms.resnames))

memb_proa = u.select_atoms("not resname TIP3 POT CLA")
protein = u.select_atoms("protein")

# Select helix residues
dssp = DSSP(protein).run()
ss = dssp.results.dssp[0]
resids = dssp.results.resids

is_helix = ss == "H"
helical_resids = resids[is_helix]
print(helical_resids)

helical_segments = np.split(
    helical_resids,
    np.where(np.diff(np.where(is_helix)[0]) > 1)[0] + 1
)
if not helical_segments:
    raise ValueError("DSSP found no helical segments.")

amphipathic_helix_resids = [
    segment
    for segment in helical_segments
    if np.isin(hydrophobic_residues, segment).all()
]
if not amphipathic_helix_resids:
    raise ValueError("No helical segment contains all hydrophobic residues.")

helix_selection = "resid " + " ".join(
    map(str, helical_resids)
)

helix = protein.select_atoms(
    helix_selection
    + " and name CA"
)

if len(helix) == 0:
    raise ValueError("No helical atoms selected")

# Select hydrophobic residues
hyp_selection = "resid " + " ".join(
    map(str, hydrophobic_residues)
)

hydrophobic = protein.select_atoms(
    hyp_selection
    + " and not backbone"
    + " and not name H*"
)

if len(hydrophobic) == 0:
    raise ValueError("No hydrophobic atoms selected")


# ------------------------------------
# CALCULATE CENTERS
# ------------------------------------

helix_center = helix.center_of_geometry()

hydrophobic_center = hydrophobic.center_of_geometry()


# ------------------------------------
# HELIX AXIS
# ------------------------------------
coords = helix.positions.astype(float)

# Center coordinates
centered = coords - coords.mean(axis=0)

# Singular value decomposition
U, S, Vt = np.linalg.svd(
    centered,
    full_matrices=False
)

# First principal component
helix_axis = Vt[0]

# Normalize
helix_axis /= np.linalg.norm(helix_axis)


# ------------------------------------
# HYDROPHOBIC FACE DIRECTION
# ------------------------------------
face_vector = hydrophobic_center - helix_center

face_vector = (
    face_vector
    - np.dot(face_vector, helix_axis) * helix_axis
)

face_vector /= np.linalg.norm(face_vector)


# ------------------------------------
# ROTATE HELIX AXIS AND FACE
# ------------------------------------

# Desired directions
if orient_hydrophobic_face_toward_membrane:
    target_face = np.array([0.0, 0.0, -1.0])
    target_helix_axis = np.array([1.0, 0.0, 0.0])
else:
    target_face = np.array([0.0, 0.0, 1.0])
    target_helix_axis = np.array([1.0, 0.0, 0.0])

rotation, _ = Rotation.align_vectors(
    [target_helix_axis, target_face],
    [helix_axis, face_vector]
)

# Translate helix center to origin
protein.positions -= helix_center

# Rotate all atoms around the origin
protein.positions = rotation.apply(
    protein.positions
)

# Translate helix back to original position above membrane
if membrane_included_in_system:
    protein.positions += helix_center

# ------------------------------------
# SAVE STRUCTURE
# ------------------------------------
if membrane_included_in_system:
    if orient_hydrophobic_face_toward_membrane:
        destination = PATH / protein_name / membrane_name
        destination.mkdir(parents=True, exist_ok=True)
        system.select_atoms("all").write(destination / "input.gro")
        print("Protein oriented with hydrophobic face TOWARD membrane")
    else:
        destination = PATH / "orientation_control" / protein_name / membrane_name
        destination.mkdir(parents=True, exist_ok=True)
        u.select_atoms("all").write(destination / "input.gro")
        print("Protein oriented with hydrophobic face AWAY from membrane")
else:
    if orient_hydrophobic_face_toward_membrane:
        destination = PATH
        destination.mkdir(parents=True, exist_ok=True)
        protein.write(destination / f"{protein_name}_oriented.pdb")
        print("Protein oriented with hydrophobic face TOWARD membrane")
    else:
        destination = PATH
        destination.mkdir(parents=True, exist_ok=True)
        protein.write(destination /  f"{protein_name}_inversely_oriented.pdb")
        print("Protein oriented with hydrophobic face AWAY from membrane")
