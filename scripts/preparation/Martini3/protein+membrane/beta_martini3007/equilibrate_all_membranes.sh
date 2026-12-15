#!/usr/bin/env bash
# Run Martini3 minimization and equilibration sequentially across membrane systems. Write GROMACS minimization and equilibration files in each system directory.

# Execution notes and configuration
# Run Martini3 minimization and equilibration sequentially for every system.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../.." && pwd)"
system_root="$PROJECT_ROOT/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007"
mdp_subdirectory="Martini3/in_membrane/protein+membrane/beta_martini3007"
dry_run=false

# Print command-line usage and workflow details.
usage() {
    cat <<'EOF'
Usage: bash equilibrate_all_membranes.sh [--root DIRECTORY] [--dry-run]

Run equilibrate_membrane_Martini3.sh in each DIRECTORY/<protein>/<membrane>.
Default root: project simulations/Martini3/protein+membrane.
Runs sequentially and stops on the first failure. Writes em.* and eq.* in
each system directory using the existing template's hardware and MDP settings.
--dry-run prints commands without checking inputs or running simulations.
EOF
}

# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            [[ $# -ge 2 && -n "$2" ]] || { echo 'Error: --root requires a directory.' >&2; exit 1; }
            system_root="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Error: unknown argument: %s\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done

[[ -d "$system_root" ]] || { printf 'Error: missing directory: %s\n' "$system_root" >&2; exit 1; }
system_root="$(cd -- "$system_root" && pwd)"
shopt -s nullglob
systems=("$system_root"/*/*/)
[[ ${#systems[@]} -gt 0 ]] || { printf 'Error: no protein/membrane directories in %s\n' "$system_root" >&2; exit 1; }

if ! "$dry_run"; then
    for executable in bash gmx gmx_d; do
        command -v "$executable" >/dev/null 2>&1 || { printf 'Error: executable not found: %s\n' "$executable" >&2; exit 1; }
    done
    # Check all systems before starting the batch.
    for system in "${systems[@]}"; do
        for input in system_KCl.gro system_insane.top index.ndx; do
            [[ -r "$system$input" ]] || { printf 'Error: missing or unreadable input: %s\n' "$system$input" >&2; exit 1; }
        done
    done
fi

for system in "${systems[@]}"; do
    printf '\nSystem: %s\n' "${system#"$system_root"/}"
    if "$dry_run"; then
        printf '(cd %q && bash %q %q)\n' "$system" "$SCRIPT_DIR/equilibrate_membrane_Martini3.sh" "$mdp_subdirectory"
    else
        # The Bash template stops if any GROMACS command fails.
        (cd -- "$system" && bash "$SCRIPT_DIR/equilibrate_membrane_Martini3.sh" "$mdp_subdirectory")
    fi
done
printf '\nProcessed %s systems (dry-run: %s).\n' "${#systems[@]}" "$dry_run"
