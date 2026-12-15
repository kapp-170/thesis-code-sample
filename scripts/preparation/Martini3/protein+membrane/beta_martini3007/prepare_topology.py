
"""Complete an Insane topology with project Martini3 includes while preserving molecule
order and counts. Print the topology preview or write the requested topology file."""

import argparse
import os
from pathlib import Path
import re

# Reuse the adjacent builder's molecule definitions and ITP reader.
from build_membranes import LIPID_FILES, PROTEINS, TOPPAR_ROOT, read_molecules


# Selections and data preparation
def prepare_topology(source, destination, protein):
    """Return topology text while preserving molecule row order and counts."""
    lines = source.read_text().splitlines(keepends=True)
    sections = []
    rows = []
    section = ""
    for index, raw in enumerate(lines):
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        match = re.fullmatch(r"\[\s*(\w+)\s*\]", code)
        if match:
            section = match[1]
            sections.append((section, index))
        elif code.startswith("#include") and not section:
            continue  # Replace the prototype's include block as a whole.
        elif code.startswith("#"):
            raise ValueError(f"Unsupported preprocessor directive: {code}")
        elif section == "molecules":
            fields = code.split()
            if len(fields) != 2 or not fields[1].isdigit():
                raise ValueError(f"Invalid molecule row: {code}")
            rows.append((index, fields[0]))
        elif section != "system":
            raise ValueError(f"Unexpected topology content: {code}")
    if [name for name, _ in sections] != ["system", "molecules"]:
        raise ValueError("Expected one [ system ] followed by one [ molecules ]")
    protein_rows = [index for index, name in rows if name in ("Protein", "molecule_0")]
    if len(protein_rows) != 1:
        raise ValueError("Expected exactly one Protein or molecule_0 row")

    membrane = TOPPAR_ROOT / "membrane"
    lipid_names = {name for _, name in rows if name in LIPID_FILES}
    includes = [TOPPAR_ROOT / "martini_v3.0.0.itp",
                TOPPAR_ROOT / "martini_v3.0.0_ffbonded_v2.itp"]
    includes.extend(membrane / filename for filename in sorted(
        {LIPID_FILES[name] for name in lipid_names}))
    protein_itp = TOPPAR_ROOT / "protein" / "beta_martini3007" / f"{protein}.itp"
    if set(read_molecules(protein_itp)) != {"molecule_0"}:
        raise ValueError(f"Expected molecule_0 in {protein_itp}")
    includes.extend([protein_itp,
                     TOPPAR_ROOT / "martini_v3.0.0_ions_v1_with_K.itp",
                     TOPPAR_ROOT / "martini_v3.0.0_solvents_v1.itp"])
    for path in includes:
        if not path.is_file():
            raise FileNotFoundError(path)
    defined = set()
    for path in includes[2:]:
        models = read_molecules(path)
        if defined.intersection(models):
            raise ValueError(f"Duplicate molecule definitions in {path}")
        defined.update(models)
    for _, name in rows:
        if name != "Protein" and name not in defined:
            raise ValueError(f"No included definition for molecule {name}")

    index = protein_rows[0]
    lines[index] = re.sub(r"^(\s*)\S+", r"\g<1>molecule_0", lines[index], count=1)
    header = "".join(
        f'#include "{Path(os.path.relpath(path, destination.parent)).as_posix()}"\n'
        for path in includes
    )
    return header + "\n" + "".join(lines[sections[0][1]:])


# Workflow and output
def main():
    """Parse command-line arguments and run the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path, help="Input system_insane.top")
    parser.add_argument("--protein", required=True)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="Write a new topology; refuse existing files")
    output.add_argument("--in-place", action="store_true", help="Explicitly update the input topology")
    args = parser.parse_args()
    source = args.topology.resolve()
    destination = args.output.resolve() if args.output else source
    try:
        result = prepare_topology(source, destination, args.protein)
        if args.in_place:
            source.write_text(result)
        elif args.output:
            with destination.open("x") as handle:
                handle.write(result)
        else:
            print(result, end="")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
