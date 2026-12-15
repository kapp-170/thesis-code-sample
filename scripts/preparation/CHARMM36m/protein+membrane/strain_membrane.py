"""Apply incremental membrane area strain with GROMACS equilibration for protein–membrane
or membrane-only systems. Execution writes strain-step run files and area_strain.csv."""

import argparse
from collections import deque
import math
from pathlib import Path
import shutil
import subprocess
import shlex
import csv

ROOT = Path(__file__).resolve().parents[3]
MDP = "CHARMM36m/in_membrane/strained_membrane"
MEMBRANE_MDP = "CHARMM36m/in_water/membrane/strained_membrane"
PROTEINS = ("wt_cpx", "a8e_cpx", "v4e_cpx", "amphi", "endo", "epsin")
MEMBRANES = ("synaptic_vesicle", "plasma_membrane")

# Data reading and input discovery
def read_box_size(path:Path):
    """Read and validate square xy box dimensions from a GRO file, returning lengths in nm."""
    with open(path) as f:
        last_line = next(iter(deque(f, maxlen = 1))).rstrip("\n")
    x = float(last_line.split()[0])
    y = float(last_line.split()[1])
    z = float(last_line.split()[2])
    if x <= 0 or y <= 0 or z <= 0 or not math.isclose(x, y):
        raise ValueError(f"Invalid box size: {path}")
    return x, y, z

# Geometry and calculations
def increase_area(path:Path, strain:float):
    """Return box dimensions and initial, target and added membrane areas for the chosen strain."""
    x, y, z = read_box_size(path)
    xy_area = x ** 2
    tot_area_increase = xy_area * strain
    new_area = xy_area + tot_area_increase
    return x, y, z, xy_area, new_area, tot_area_increase

def step_size(current_length, new_area:float | int, nsteps:int = 7):
    """Return the box-length increment needed to reach the target area in equal steps."""
    new_length = math.sqrt(new_area)
    tot_length_increase = new_length - current_length
    step_size = tot_length_increase / nsteps
    return step_size

# File output
def write_csv(area_results, path):
    """Write membrane area and strain-step summaries to the destination CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if area_results:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=area_results[0].keys()
            )
            writer.writeheader()
            writer.writerows(area_results)

        print(f"CSV saved to: {path}")

# Workflow and output
def main():
    """Parse command-line arguments and run the workflow."""
    # Read configuration and validate the selected system layout.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("protein+membrane", "membrane"),
                        default="protein+membrane", help="System layout (default: protein+membrane)")
    parser.add_argument("--protein", choices=("all", *PROTEINS), default=None)
    parser.add_argument("--membrane", choices=("all", *MEMBRANES), default="all")
    parser.add_argument("--replica", help="Membrane-only replica name, e.g. R1; default: all R<number> directories")
    parser.add_argument("--strain", type=float, default=0.165)
    parser.add_argument("--input-root", type=Path,
                        help="Override simulations/CHARMM36m/<system>/strained_membrane")
    parser.add_argument("--output-root", type=Path, help="Default: input root; must contain each system's topology and index")
    parser.add_argument("--reference-tpr", type=Path,
                        help="Initial reference TPR for a single selected system; default: matching unstrained_membrane/<protein>/<membrane>/eq_6.tpr or unstrained_membrane/<membrane>/<replica>/eq_6.tpr")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.system == "membrane" and args.protein is not None:
        parser.error("--protein is only valid with --system protein+membrane")
    if args.replica and args.system != "membrane":
        parser.error("--replica is only valid with --system membrane")
    if args.replica and not (args.replica.startswith("R") and args.replica[1:].isdigit()):
        parser.error("--replica must be a replica name such as R1")
    if not math.isfinite(args.strain) or args.strain <= -1:
        parser.error("--strain must be finite and greater than -1")
    proteins = (None,) if args.system == "membrane" else (
        PROTEINS if args.protein == "all" else (args.protein or "wt_cpx",)
    )
    membranes = MEMBRANES if args.membrane == "all" else (args.membrane,)
    input_root = (args.input_root or ROOT / "simulations/CHARMM36m" / args.system / "strained_membrane").resolve()
    output_root = (args.output_root or input_root).resolve()
    mdp = MEMBRANE_MDP if args.system == "membrane" else MDP

    gmx = shutil.which("gmx")
    if args.execute and not gmx:
        parser.error("gmx is not on PATH")
    equilibrate = ROOT / "scripts/preparation/CHARMM36m/protein+membrane/equilibrate_membrane_CHARMM36m.sh"
    if not equilibrate.is_file():
        parser.error(f"Equilibration script not found: {equilibrate}")

    area_results = []

    # Discover protein/membrane systems or membrane-only replicas.
    systems = []
    for protein in proteins:
        for membrane in membranes:
            if protein:
                systems.append((protein, membrane, "", Path(protein) / membrane))
                continue
            membrane_dir = input_root / membrane
            if args.replica:
                replicas = [membrane_dir / args.replica]
            elif membrane_dir.is_dir():
                replicas = sorted(
                    (path for path in membrane_dir.iterdir()
                     if path.is_dir() and path.name.startswith("R") and path.name[1:].isdigit()),
                    key=lambda path: (int(path.name[1:]), path.name),
                )
            else:
                replicas = []
            if not replicas:
                parser.error(f"No R<number> replica directories found in {membrane_dir}")
            for replica in replicas:
                if not (replica / "input.gro").is_file():
                    parser.error(f"Required input not found: {replica / 'input.gro'}")
                systems.append((None, membrane, replica.name, Path(membrane) / replica.name))
    if args.reference_tpr and len(systems) != 1:
        parser.error("--reference-tpr requires a single system; select --membrane and --replica")

    # Calculate target areas and the equal box-length increments.
    for protein, membrane, replica, relative_path in systems:
        print(f"\nProcessing {relative_path}")

        input_path = input_root / relative_path
        gro = input_path / "input.gro"

        strain = args.strain
        x, y, z, *area_info = increase_area(gro, strain)

        nsteps = 7
        step = step_size(x, area_info[1], nsteps)

        area_results.append({
            "protein": protein or "",
            "membrane": membrane,
            **({"replica": replica} if args.system == "membrane" else {}),
            "initial_area_nm2": area_info[0],
            "final_area_nm2": area_info[1],
            "area_increase_nm2": area_info[2],
            "step_size_nm": step
        })

        destination = output_root / relative_path

        final_gro = destination / "strain_7" / "eq_6.gro"
        if final_gro.is_file():
            print(f"Skipping completed simulation: {relative_path}")
            continue

        previous_tpr = (args.reference_tpr.resolve() if args.reference_tpr else
                        ROOT / "simulations/CHARMM36m" / args.system / "unstrained_membrane" / relative_path / "eq_6.tpr")
        previous_gro = gro
        print(f"Reference TPR: {previous_tpr}")
        print(f"MDP directory: {mdp}")
        if args.execute:
            for required in (previous_tpr, input_path / "index.ndx",
                             destination / "index.ndx", destination / "topol.top"):
                if not required.is_file():
                    parser.error(f"Required input not found: {required}")

        # Reconstruct, expand and equilibrate each successive strain step.
        for step_number in range(1, nsteps + 1):
            print(f"\nStrain step {step_number}/{nsteps}")

            subdir = destination / f"strain_{step_number}"
            strained_gro = subdir / f"strain_{step_number}.gro"
            previous_gro_whole = subdir / "input_whole.gro"

            print(f"Output: {subdir}")

            if args.execute:
                subdir.mkdir(parents=True, exist_ok=True)

                x_new = x + step_number * step
                y_new = y + step_number * step

                _, _, z_current = read_box_size(previous_gro)

                command1 = [
                    gmx, "trjconv",
                    "-s", str(previous_tpr),
                    "-f", str(previous_gro),
                    "-o", str(previous_gro_whole),
                    "-n", str(input_path / "index.ndx"),
                    "-pbc", "mol"
                ]
                subprocess.run(
                    command1,
                    input="SYSTEM\n", text=True,
                    cwd=input_path, stderr=subprocess.STDOUT, check=True
                )

                command2 = [
                    gmx, "editconf",
                    "-f", str(previous_gro_whole),
                    "-n", str(input_path / "index.ndx"),
                    "-box", str(x_new), str(y_new), str(z_current),
                    "-o", strained_gro,
                ]
                print("Command:", shlex.join(map(str, command2)))
                subprocess.run(
                    command2,
                    input="SYSTEM\nSYSTEM\n", text=True,
                    cwd=destination, stderr=subprocess.STDOUT, check=True
                )

                command3 = [
                    "bash", str(equilibrate),
                    "--mdp", mdp,
                    "--output-dir", str(subdir),
                    "--init", f"strain_{step_number}",
                ]
                print("Command:", shlex.join(map(str, command3)))
                subprocess.run(
                    command3,
                    cwd=destination, stderr=subprocess.STDOUT, check=True
                )

                previous_tpr = subdir / f"eq_6.tpr"
                previous_gro = subdir / f"eq_6.gro"

        if args.execute:
            x_final, y_final, z_final = read_box_size(previous_gro)
            actual_area = x_final * y_final
            initial_area = area_info[0]
            actual_strain = (actual_area - initial_area) / initial_area

            print(f"Actual area strain: {actual_strain:.2%}")

    # Write the batch area summary after execution.
    if args.execute:
        write_csv(area_results, output_root / "area_strain.csv")

if __name__ == "__main__":
    main()
