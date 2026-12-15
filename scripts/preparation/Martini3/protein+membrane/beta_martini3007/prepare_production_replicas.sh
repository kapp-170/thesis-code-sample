#!/usr/bin/env bash
# Prepare three GROMACS production replicas from equilibrated structures. Write md.tpr, mdout.mdp and grompp.log for each replica.

# Execution notes and configuration
# Preprocess three Martini3 production replicas; never launch dynamics.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../.." && pwd)"

system_root="$PROJECT_ROOT/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007"
mdp="$PROJECT_ROOT/mdp/Martini3/in_membrane/protein+membrane/beta_martini3007/md.mdp"
output_root=""
dry_run=false

# Print command-line usage and workflow details.
usage() {
    cat <<'EOF'
Usage: bash prepare_production_replicas.sh [--root DIRECTORY] [--output-root DIRECTORY] [--dry-run]

Read eq_2.gro, system_insane.top and index.ndx in each ROOT/<protein>/<membrane>.
Default ROOT: project simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007.
Use the project's mdp/Martini3/in_membrane/protein+membrane/beta_martini3007/md.mdp.
Write R1, R2 and R3 beneath each system (or OUTPUT_ROOT/<protein>/<membrane>).
Each replica gets md.tpr, mdout.mdp and grompp.log.
Existing replica directories are refused.
--dry-run checks inputs and destinations, then prints commands without writing.
No mdrun is executed. Stops at the first error; partial outputs are retained.
EOF
}

# Print an error message and exit with a failure status.
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root|--output-root)
            [[ $# -ge 2 && -n "$2" ]] || die "$1 requires a directory."
            case "$1" in
                --root) system_root="$2" ;;
                --output-root) output_root="$2" ;;
            esac
            shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1" ;;
    esac
done

[[ -d "$system_root" ]] || die "Missing directory: $system_root"
system_root="$(cd -- "$system_root" && pwd)"
if [[ -z "$output_root" ]]; then
    output_root="$system_root"
elif [[ "$output_root" != /* ]]; then
    output_root="$PWD/$output_root"
fi
[[ -s "$mdp" && -r "$mdp" ]] || die "Missing or unreadable MDP: $mdp"
# Independent starts require generation of new velocities in the shared MDP.
awk -F= '
    { sub(/;.*/, ""); key=tolower($1); gsub(/[ \t_-]/, "", key) }
    key == "genvel" { value=tolower($2); gsub(/[ \t\r]/, "", value) }
    END { exit(value != "yes") }
' "$mdp" || die "Production MDP must set gen-vel = yes for independent starts."
shopt -s nullglob
systems=()
for system in "$system_root"/*/*; do
    [[ -d "$system" ]] || continue
    systems+=("$system")
done
[[ ${#systems[@]} -gt 0 ]] || die "No protein/membrane directories in $system_root"

# Preflight the entire batch before creating any outputs.
for system in "${systems[@]}"; do
    for input in eq_2.gro system_insane.top index.ndx; do
        [[ -s "$system/$input" && -r "$system/$input" ]] || die "Missing or empty input: $system/$input"
    done
    for replica in 1 2 3; do
        destination="$output_root/${system#"$system_root"/}/R$replica"
        [[ ! -e "$destination" && ! -L "$destination" ]] || die "Destination already exists: $destination"
    done
done
if ! "$dry_run"; then
    command -v gmx >/dev/null 2>&1 || die "gmx is not on PATH."
fi

for system in "${systems[@]}"; do
    for replica in 1 2 3; do
        destination="$output_root/${system#"$system_root"/}/R$replica"
        command=(gmx grompp -f "$mdp" -c "${system}/eq_2.gro"
            -p "${system}/system_insane.top" -n "${system}/index.ndx"
            -o "${destination}/md.tpr" -po "${destination}/mdout.mdp"
            -maxwarn 2
            )
        printf '\nSystem: %s (R%s)\n' "${system#"$system_root"/}" "$replica"
        if "$dry_run"; then
            printf '(cd %q && ' "$system"
            printf '%q ' "${command[@]}"
            printf '> %q/grompp.log 2>&1)\n' "$destination"
            continue
        fi
        mkdir -p -- "$(dirname -- "$destination")"
        mkdir -- "$destination"
        # Retain the topology include resolution used during equilibration.
        if ! (cd -- "$system" && "${command[@]}") > "$destination/grompp.log" 2>&1; then
            cat "$destination/grompp.log" >&2
            die "grompp failed; inspect $destination/grompp.log"
        fi
    done
done
printf '\nPrepared three replicas for %s systems (dry-run: %s).\n' "${#systems[@]}" "$dry_run"
