#!/usr/bin/env bash
# Create protein, membrane and solvent index groups for the configured systems. Write index.ndx files in the system directories.

# Execution notes and configuration
# Create protein+lipid and water+ion groups for the current Martini3 systems.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../.." && pwd)"
system_root="$PROJECT_ROOT/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007"
dry_run=false

# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --system_root)
            [[ $# -ge 2 && -n "$2" ]] || { echo 'Missing --system_root directory.' >&2; exit 1; }
            system_root="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help)
            echo 'Usage: bash make_all_indices.sh [--system_root DIRECTORY] [--dry-run]'
            echo 'Writes index.ndx beside each <protein>/<membrane>/system_KCl.gro; overwrites existing indices.'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

[[ -d "$system_root" ]] || { echo "Missing directory: $system_root" >&2; exit 1; }
shopt -s nullglob
structures=("$system_root"/*/*/system_KCl.gro)
[[ ${#structures[@]} -gt 0 ]] || { echo "No system_KCl.gro files under $system_root" >&2; exit 1; }
if ! "$dry_run"; then
    command -v gmx >/dev/null || { echo 'gmx is not on PATH.' >&2; exit 1; }
fi

# Current systems contain protein, lipids, W water, and K/CL ions only.
# The complement puts every protein and lipid bead in PROA_MEMB.
selection='"PROA_MEMB" not resname W K CL; "W_Ion" resname W K CL'
for structure in "${structures[@]}"; do
    output_root=${structure%/*}
    printf 'Creating %s\n' "${output_root}/index.ndx"
    if ! "$dry_run"; then
        printf 'q\n' | gmx make_ndx -f "$structure" -o "${output_root}/default.ndx"
        gmx select -s "$structure" -on "${output_root}/selected.ndx" -select "$selection"
        cat "${output_root}/default.ndx" "${output_root}/selected.ndx" \
            > "${output_root}/index.ndx"
        rm -f "${output_root}/default.ndx" "${output_root}/selected.ndx"
    fi
done
