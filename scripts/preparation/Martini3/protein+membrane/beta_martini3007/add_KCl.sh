#!/usr/bin/env bash
# Add potassium and chloride ions to a solvated Martini3 system. Write ions.tpr and system_KCl.gro and update the system topology.

# Execution notes and configuration
# Add KCl ions to the system.gro in the working directory. The ion number is defined using the --np and --nn arguments.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../.." && pwd)"
MDP_DIR="$PROJECT_ROOT/mdp/Martini3/in_membrane/protein+membrane/beta_martini3007"
dry_run=false

# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --np)
            [[ $# -ge 2 ]] || { echo "Missing value for --np" >&2; exit 1; }
            np=$2; shift 2 ;;
        --nn)
            [[ $# -ge 2 ]] || { echo "Missing value for --nn" >&2; exit 1; }
            nn=$2; shift 2 ;;
        -h|--help)
            echo 'Usage: bash add_KCl.sh [--np number_of_K] [--nn number_of_CL] [--dry-run]'
            echo 'Writes ions.tpr and system_KCl.gro beside the system.gro'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if ! "$dry_run"; then
    command -v gmx >/dev/null || { echo 'gmx is not on PATH.' >&2; exit 1; }
fi

# Output files
output="system_KCl.gro"
tmp="ions.tpr"

if [[ -e "$output" || -L "$output" ]]; then
    printf '%s already exists\nProcess stopped.\n' "$output"
    exit 0
fi

# Current systems contain protein, lipids and W water only.
# The complement adds KCl ions.
printf 'Will add %s K and %s CL ions\n' "${np}" "${nn}"

if [[ ! -e "$tmp" ]]; then
    if ! "$dry_run"; then
        gmx grompp \
            -f "${MDP_DIR}/em.mdp" \
            -r system.gro \
            -c system.gro \
            -p system_insane.top \
            -o "$tmp"
    fi
else
    printf 'Using existing %s for genion.\n' "$tmp"
fi

if ! "$dry_run"; then
    printf 'W\n' | gmx genion -s ions.tpr -o system_KCl.gro -p system_insane.top -pname K -nname CL -np "${np}" -nn "${nn}"
    printf 'Success! Added %s K and %s CL ions\n' "${np}" "${nn}"
fi