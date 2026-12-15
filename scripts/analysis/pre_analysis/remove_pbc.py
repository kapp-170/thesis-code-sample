"""Preprocess trajectories with GROMACS to center molecules and remove periodic-boundary
artifacts, solvent or membrane atoms. Execution writes derived GRO structures and XTC
trajectories under analysis/."""

# Imports
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import shlex


# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path, help="Path to simulation directory with all input files; relative to project root")
    inputs.add_argument("--parent-dir", type=Path, help="Path to parent directory of simulation directories; relative to project root")

    p.add_argument("--tpr", type=Path, default=Path("md.tpr"), help="TPR filename")
    p.add_argument("--xtc", type=Path, default=Path("md.xtc"), help="XTC filename")
    p.add_argument("--gro", type=Path, default=Path("md.gro"), help="GRO filename")
    p.add_argument("--remove", choices=["pbc", "pbc_solv", "memb"], default="pbc_solv")
    p.add_argument("--system", help="System type", choices=["protein", "protein+membrane"], default="protein")
    p.add_argument("--resolution", type=str.upper, choices=["AA", "CG"], default="AA")
    p.add_argument("--execute", action="store_true")

    return p


# Data reading and input discovery
def find_index_file(input_dir: Path) -> Path:
    """Search the input directory and ancestors; return the first index.ndx Path."""
    input_dir = input_dir
    directory = input_dir if input_dir.is_dir() else input_dir.parent
    for candidate in (directory, *directory.parents):
        if (candidate / "index.ndx").is_file():
            return candidate / "index.ndx"
    raise RuntimeError(f"Cannot find index.ndx above {input_dir}")


def find_destination(
        input_dir: Path,
        simulations_root: Path,
        analysis_root: Path
) -> Path:
    """Return the analysis path corresponding to a simulation input directory."""
    if input_dir.is_relative_to(simulations_root):
        destination = analysis_root / input_dir.relative_to(
            simulations_root
        )
    elif input_dir.is_relative_to(analysis_root):
        destination = input_dir
    else:
        raise RuntimeError(f"{input_dir} is not relative to analysis or simulations root")
    return destination

def find_tpr(
        input_dir: Path,
        analysis_root: Path,
        simulations_root: Path,
        tpr_filename : str
) -> Path:
    """Return the path to the .tpr file for --remove memb"""
    tpr = simulations_root / input_dir.relative_to(analysis_root) / tpr_filename
    return tpr


# Workflow and output
def run(args: argparse.Namespace):
    """Preview or execute GROMACS preprocessing for selected replicas. Returns None."""
    gmx = shutil.which("gmx")
    if not gmx:
        raise RuntimeError("gmx is not on PATH")

    required_files = [args.tpr, args.xtc] if args.remove != "memb" else ["no_pbc_solv.gro", "no_pbc_solv.xtc"]

    # Single-replica input
    if args.input_dir:
        input_dir = PROJECT_ROOT / args.input_dir
        if all(
                (input_dir / filename).is_file()
                for filename in required_files
        ):
            input_dirs = (input_dir,)
        else:
            raise RuntimeError(f"{required_files} do not exist in {input_dir}")

    # Batch inputs
    elif args.parent_dir:
        input_dirs = []
        parent_dir = PROJECT_ROOT / args.parent_dir
        if args.system == "protein":
            system_dirs = [parent_dir / protein for protein in PROTEINS]
        else:
            system_dirs = [parent_dir / protein / membrane
                           for protein in PROTEINS
                           for membrane in MEMBRANES
            ]
        # System processing
        for system_dir in system_dirs:
            for item in system_dir.iterdir():
                if item.is_dir() and all(
                    (item / filename).is_file()
                    for filename in required_files
                ):
                    input_dirs.append(item)
                elif item.is_dir() and item.name.startswith("R"):
                    print(f"Skipping {item} (missing required input files)")

        if not input_dirs:
            raise RuntimeError(f"No valid simulation directories found under {parent_dir}")
    else:
        raise ValueError(f"Provide either --input_dir or --parent_dir")

    for input_dir in input_dirs:
        print(f"Processing {input_dir}")
        input_dir = input_dir.expanduser().resolve()
        # Simulation inputs
        TPR = input_dir / args.tpr if args.remove != "memb" else find_tpr(input_dir, ANALYSIS_ROOT, SIMULATIONS_ROOT, args.tpr)
        XTC = input_dir / args.xtc if args.remove != "memb" else "no_pbc_solv.xtc"
        IDX = find_index_file(input_dir) if args.remove != "memb" else None

        prefix = "no_" + args.remove
        output_dir = find_destination(input_dir, SIMULATIONS_ROOT, ANALYSIS_ROOT)
        if args.execute:
            output_dir.mkdir(parents=True, exist_ok=True)

        # PBC correction and centering
        command1 = [
            gmx, "trjconv",
            "-s", str(TPR),
            "-f", str(XTC),
            "-o", str(output_dir / f"{prefix}.xtc"),
            "-pbc", "mol",
            "-center"
        ]

        command1 += ["-n", str(IDX)]  if IDX else []

        # GROMACS commands
        commands = [command1]

        # Solvent or Membrane removal
        if args.remove != "pbc":
            if (input_dir / args.gro).is_file() or (input_dir / "no_pbc_solv.gro").is_file():
                GRO = input_dir / args.gro if args.remove != "memb" else input_dir / "no_pbc_solv.gro"

                command2 = [
                    gmx, "trjconv",
                    "-s", str(TPR),
                    "-f", str(GRO),
                    "-o", str(output_dir / f"{prefix}.gro"),
                ]
                command2 += ["-n", str(IDX)] if IDX else []

            else:
                if args.remove == "memb":
                    raise ValueError(f"no_pbc_solv.gro is not a file in {input_dir}")

                # Structure command
                command2 = [
                    gmx, "trjconv",
                    "-s", str(TPR),
                    "-f", str(XTC),
                    "-o", str(output_dir / f"{prefix}.gro"),
                    "-n", str(IDX),
                    "-dump", "0"
                ]
            commands.append(command2)

            # Output selections
            if args.system == "protein":
                selection2 = "SOLU\n"
                selection1 = 2 * selection2
                selections = (selection1, selection2)
            elif args.remove != "memb":
                group_name = {
                    "AA": "SOLU_MEMB",
                    "CG": "PROA_MEMB"
                }
                # Output group
                selection2 = f"{group_name[args.resolution]}\n"
                selection1 = "MEMB\n" + f"{group_name[args.resolution]}\n"
                selections = (selection1, selection2)

            elif args.remove == "memb":
                # Output group
                selection = 2 * "Protein\n"
                selections = (selection, selection)

            for command, selection in zip(commands, selections, strict=True):
                print("Command:", shlex.join(command))
                print("Selections:", repr(selection))
                # Command execution
                if args.execute:
                    subprocess.run(
                        command,
                        input = selection, text=True,
                        cwd=input_dir, stderr=subprocess.STDOUT, check=True
                    )
            continue

        # PBC-only output
        selection = "System\n"

        if args.system == "protein":
            selection = f"SOLU\n" + selection

        elif args.system == "protein+membrane":
            selection = f"MEMB\n" + selection

        print("Command:", shlex.join(command1))
        print("Selections:", repr(selection))
        # Command execution
        if args.execute:
            subprocess.run(
                command1,
                input = selection, text=True,
                cwd=input_dir, stderr=subprocess.STDOUT, check=True
            )
    print(f"Success! (dry-run = {not args.execute})")


def main():
    """Parse arguments and run the workflow, reporting CLI errors. Returns None."""
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.exit(2, f"error: {exc}\n")


# Command-line entry point
if __name__ == "__main__":
    main()
