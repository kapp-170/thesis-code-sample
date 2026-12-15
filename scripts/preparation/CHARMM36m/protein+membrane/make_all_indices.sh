#!/usr/bin/env bash
# Create protein, membrane and solvent index groups for the configured systems. Write index.ndx files in the system directories.

# Execution notes and configuration
# Create protein+lipid and water+ion groups for the current Martini3 systems.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
root="$PROJECT_ROOT/simulations/CHARMM36m/protein+membrane"
orientation_control=false
dry_run=false

# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            [[ $# -ge 2 && -n "$2" ]] || { echo 'Missing --root directory.' >&2; exit 1; }
            root="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --orientation_control) orientation_control=true; shift ;;
        -h|--help)
            echo 'Usage: bash make_all_indices.sh [--root DIRECTORY] [--dry-run]'
            echo 'Writes index.ndx beside each <protein>/<membrane>/system.gro; skips existing indices.'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

[[ -d "$root" ]] || { echo "Missing directory: $root" >&2; exit 1; }
shopt -s nullglob
if "$orientation_control"; then
    root="$PROJECT_ROOT/simulations/CHARMM36m/protein+membrane/orientation_control"
fi

structures=("$root"/*/*/input.gro)
[[ ${#structures[@]} -gt 0 ]] || { echo "No input.gro files under $root" >&2; exit 1; }
if ! "$dry_run"; then
    command -v gmx >/dev/null || { echo 'gmx is not on PATH.' >&2; exit 1; }
fi

# Current systems contain protein, lipids, W water, and K/CL ions only.
# The complement puts every protein bead in SOLU and lipid bead in MEMB, names solvent & ions SOLV,
# and combines protein and membrane in SOLU_MEMB.
selection='solu_memb = not resname TIP3 POT CLA;

          "SOLU_MEMB" solu_memb;
          "SOLV" resname TIP3 POT CLA;
          "MEMB" solu_memb and not group "Protein";
          "SOLU" solu_memb and group "Protein"'

for structure in "${structures[@]}"; do
    output="${structure%/*}/index.ndx"
    if [[ -e "$output" || -L "$output" ]]; then
        printf 'Skipping existing %s\n' "$output"
        continue
    fi
    printf 'Creating %s\n' "$output"
    if ! "$dry_run"; then
        gmx select -s "$structure" -on "$output" -select "$selection"
    fi
done
