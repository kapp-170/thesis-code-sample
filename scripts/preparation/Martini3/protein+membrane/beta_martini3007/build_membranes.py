"""Build solvated Martini3 protein–membrane systems with exactly 100 lipids per leaflet and
no added ions. Execution writes system.gro, a prototype topology, a build log and a
validation manifest."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[5]
TOPPAR_ROOT = ROOT / "toppar/Martini3"
PROTEINS = ("wt_cpx", "a8e_cpx", "v4e_cpx", "amphi", "endo", "epsin")
# Absolute molecule counts PER LEAFLET, not weights.
MEMBRANES = {
    "synaptic_vesicle": {"POPC": 30, "DOPS": 15, "CHOL": 25, "POPE": 25, "SAPI": 5},
    "plasma_membrane": {"POPC": 35, "DOPS": 15, "CHOL": 25, "POPE": 20, "SAPI": 4, "SAP6": 1}
}
LIPID_FILES = {
    "POPC": "martini_v3.0.0_phospholipids_PC_v2.itp",
    "DOPS": "martini_v3.0.0_phospholipids_PS_v2.itp",
    "CHOL": "martini_v3.0.0_sterols_v1.itp",
    "POPE": "martini_v3.0.0_phospholipids_PE_v2.itp",
    "SAPI": "martini_v3.0.0_phospholipids_PI_v2.itp",
    "SAP6": "martini_v3.0.0_phospholipids_PI_v2.itp",
}


# Data reading and input discovery
def read_molecules(path):
    """Read molecule names, bead names and explicit charges from an ITP."""
    # No topology preprocessing is attempted. The supplied files have unconditional
    # atom definitions; fail on includes/conditionals within an atom section.
    models = {}
    section = ""
    current = None
    for raw in path.read_text().splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[] ").strip()
        elif line.startswith("#"):
            if section == "atoms":
                raise ValueError(f"Preprocessing needed in {path}: {line}")
        elif section == "moleculetype":
            current = line.split()[0]
            if current in models:
                raise ValueError(f"Duplicate molecule {current} in {path}")
            models[current] = []
        elif section == "atoms":
            fields = line.split()
            models[current].append((fields[4], float(fields[6])))
    if not models or any(not atoms for atoms in models.values()):
        raise ValueError(f"Missing molecule/atom definitions in {path}")
    return models


# Geometry and calculations
def integer_charge(atoms):
    """Sum molecular bead charges and return the validated integer charge."""
    charge = sum(q for _, q in atoms)
    if not math.isclose(charge, round(charge), abs_tol=1e-5):
        raise ValueError(f"Noninteger molecular charge: {charge}")
    return round(charge)


# Input validation
def validate(gro, pdb, composition, protein_atoms, lipid_models, total_charge):
    """Check coordinates, not just Insane's claimed topology counts."""
    source = [
        tuple(float(line[start:start + 8]) / 10 for start in (30, 38, 46))
        for line in pdb.read_text().splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    ]
    lines = gro.read_text().splitlines()
    count = int(lines[1])
    if len(lines) != count + 3:
        raise ValueError("GRO atom count does not match file length")
    atoms = [
        (line[:5], line[5:10].strip(), line[10:15].strip(),
         tuple(float(line[start:start + 8]) for start in (20, 28, 36)))
        for line in lines[2:-1]
    ]
    box = [float(value) for value in lines[-1].split()]
    if len(box) not in (3, 9) or any(abs(x) > 1e-8 for x in box[3:]):
        raise ValueError("Expected an orthorhombic box")
    if not math.isclose(box[2], 9, abs_tol=1e-5):
        raise ValueError("Unexpected box height")
    nprotein = len(protein_atoms)
    if len(source) != nprotein or [a[2] for a in atoms[:nprotein]] != [a[0] for a in protein_atoms]:
        raise ValueError("Protein coordinate/ITP bead mismatch")
    protein_xyz = [a[3] for a in atoms[:nprotein]]
    # All protein beads must undergo the same translation (within GRO rounding).
    translations = [
        tuple(a - b for a, b in zip(out, inp))
        for out, inp in zip(protein_xyz, source)
    ]
    mean_translation = [sum(t[k] for t in translations) / nprotein for k in range(3)]
    max_error = max(math.dist(t, mean_translation) for t in translations)
    if max_error > 0.002:
        raise ValueError("Protein orientation or geometry changed")
    lipid_atoms = [a for a in atoms[nprotein:] if a[1] in composition]
    if not lipid_atoms:
        raise ValueError("No lipids generated")
    # Use matching phosphate planes: different lipid headgroups extend to
    # different heights, so extrema across all lipid types can bias the center.
    # POPC occurs in both requested compositions. This is an initial flat-build
    # check, not a general estimator for curved or equilibrated membranes.
    phosphate_z = [a[3][2] for a in lipid_atoms if a[1] == "POPC" and a[2] == "PO4"]
    if not phosphate_z or max(phosphate_z) - min(phosphate_z) < 1.0:
        raise ValueError("Cannot identify two POPC phosphate planes")
    split_z = (min(phosphate_z) + max(phosphate_z)) / 2
    lower_z = [z for z in phosphate_z if z < split_z]
    upper_z = [z for z in phosphate_z if z >= split_z]
    midplane = (sum(lower_z) / len(lower_z) + sum(upper_z) / len(upper_z)) / 2
    offset = sum(x[2] for x in protein_xyz) / nprotein - midplane
    if not math.isclose(offset, 2, abs_tol=0.002):
        raise ValueError(f"Protein offset is {offset}, expected +2 nm")
    residues = {}
    for atom in lipid_atoms:
        residues.setdefault((atom[0], atom[1]), []).append(atom)
    leaflets = {"upper": Counter(), "lower": Counter()}
    for (_, name), beads in residues.items():
        if [a[2] for a in beads] != [a[0] for a in lipid_models[name]]:
            raise ValueError(f"{name} coordinate/ITP bead-order mismatch")
        leaflet = "upper" if sum(a[3][2] for a in beads) / len(beads) > midplane else "lower"
        leaflets[leaflet][name] += 1
    for leaflet, actual in leaflets.items():
        if actual != Counter(composition):
            raise ValueError(f"{leaflet}: actual {dict(actual)}, requested {composition}")
    ion_counts = Counter(a[1] for a in atoms[nprotein:] if a[1] in ("NA", "CL", "NA+", "CL-"))
    net_charge = total_charge + ion_counts["NA"] + ion_counts["NA+"] - ion_counts["CL"] - ion_counts["CL-"]
    if net_charge:
        print (f"Nonneutral system: {net_charge} e")
    nearest = min(
        math.sqrt(sum((delta - length * round(delta / length)) ** 2
                      for delta, length in zip((x - y for x, y in zip(p, a[3])), box[:3])))
        for p in protein_xyz for a in lipid_atoms
    )
    return {
        "box_nm": box[:3], "lipids_per_leaflet": leaflets,
        "protein_center_offset_nm": offset, "protein_translation_error_nm": max_error,
        "minimum_protein_lipid_distance_nm": nearest,
        "ions": ion_counts, "net_charge_e": net_charge, "total_beads": count,
    }


# Workflow and output
def main():
    """Parse command-line arguments and run the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein", choices=("all", *PROTEINS), default="wt_cpx")
    parser.add_argument("--membrane", choices=("all", *MEMBRANES), default="synaptic_vesicle")
    parser.add_argument("--output-root", type=Path, default=ROOT / "simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007")
    parser.add_argument("--seed", type=int, help="Explicit reproducible seed; default: a fresh random seed per invocation")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = secrets.randbits(32)
    insane = shutil.which("insane")
    if not insane:
        parser.error("insane is not on PATH")

    # 1. Load lipid parameters; obtain charges from the actual force-field files.
    lipid_models = {}
    for name, filename in LIPID_FILES.items():
        lipid_models[name] = read_molecules(TOPPAR_ROOT / "membrane" / filename)[name]
    jobs = []
    for protein in PROTEINS if args.protein == "all" else (args.protein,):
        pdb = ROOT / f"molecules/Martini3/protein+membrane/beta_martini3007/{protein}_cg.pdb"
        itp = TOPPAR_ROOT / "protein" / "beta_martini3007" / f"{protein}.itp"
        if not pdb.is_file():
            raise FileNotFoundError(pdb)
        models = read_molecules(itp)
        if len(models) != 1:
            raise ValueError(f"Expected one protein molecule in {itp}")
        protein_atoms = next(iter(models.values()))
        # 2. This sum includes the neutral C-terminus already encoded by martinize2.
        protein_charge = integer_charge(protein_atoms)
        for membrane in MEMBRANES if args.membrane == "all" else (args.membrane,):
            composition = MEMBRANES[membrane]
            total_charge = protein_charge + 2 * sum(
                number * integer_charge(lipid_models[name]) for name, number in composition.items()
            )
            destination = args.output_root.resolve() / protein / membrane
            if args.execute and destination.exists():
                raise FileExistsError(f"Refusing existing output: {destination}; use a new --output-root")
            # 3. '=' means exact count. '-z' fixes height; Insane derives x and y.
            # denser upper grid supplies candidate
            # sites after protein exclusion. Lower area stays at Insane's default.
            command = [
                insane, "-f", str(pdb), "-ff", "M3", "-pbc", "square", "-z", "9",
                "-au", "0.5", "-center", "-dm", "2.0",
                "-sol", "W"
            ]
            for flag in ("-l", "-u"):
                for name, number in composition.items():
                    command.extend((flag, f"{name}={number}"))
            command.extend(("-o", "system.gro", "-p", "system_insane.top"))
            jobs.append((protein, membrane, pdb, itp, protein_atoms, protein_charge,
                         total_charge, destination, command))

    for protein, membrane, pdb, itp, protein_atoms, protein_charge, total_charge, destination, command in jobs:
        print(f"\n{protein} / {membrane}: protein {protein_charge:+d} e, total {total_charge:+d} e")
        print(f"INSANE_SEED={args.seed} {shlex.join(command)}")
        print(f"Output: {destination}")
        if not args.execute:
            continue
        # 4. Build and validate in temporary storage before publishing outputs.
        stage = Path(tempfile.mkdtemp(prefix="insane-counts-"))
        print(f"Staging (retained for inspection): {stage}")
        with (stage / "insane.log").open("w") as log:
            log.write(f"INSANE_SEED={args.seed} {shlex.join(command)}\n")
            log.flush()
            subprocess.run(command, cwd=stage, env={**os.environ, "INSANE_SEED": str(args.seed)},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        try:
            checks = validate(stage / "system.gro", pdb, MEMBRANES[membrane],
                              protein_atoms, lipid_models, total_charge)
        except ValueError as error:
            (stage / "validation_error.txt").write_text(str(error) + "\n")
            raise SystemExit(f"Validation failed: {error}\nInspect retained files in {stage}") from None
        sources = [pdb, itp, *(TOPPAR_ROOT / "membrane" / f for f in set(LIPID_FILES.values()))]
        manifest = {
            "protein": protein, "membrane": membrane, "command": command, "seed": args.seed,
            "protein_charge_e": protein_charge, "solute_charge_e": total_charge,
            "checks": checks,
            "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "status": "Coordinates checked. Prototype topology only; no dynamics or grompp.",
        }
        (stage / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # 5. Never replace an earlier build, including the original Bash test.
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir()
        for name in ("system.gro", "system_insane.top", "insane.log", "build_manifest.json"):
            shutil.copy2(stage / name, destination / name)
        print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
