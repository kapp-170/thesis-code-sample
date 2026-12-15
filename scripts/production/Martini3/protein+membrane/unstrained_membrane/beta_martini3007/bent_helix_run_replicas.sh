#!/usr/bin/env bash
# Run or resume the Martini3 bent-helix WT production replicas in concurrent batches. Write GROMACS production files and mdrun.log for each replica.

# Execution notes and configuration
# Run three Martini3 production replicas.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../../.." && pwd)"

system_root="$PROJECT_ROOT/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007"
jobs=4
output_root=""
dry_run=false

# Print command-line usage and workflow details.
usage() {
    cat <<'EOF'
Usage: bash run_production_replicas.sh [OPTIONS]

Run Martini3 production simulations for three replicas per system.

Options:
  --root DIRECTORY          Root directory containing membrane systems.
  --output-root DIRECTORY   Root directory containing replica outputs.
  --jobs N                  Maximum simultaneous simulations (default: 4).
  --dry-run                 Print commands without executing them.
  -h, --help                Display this help message.

Each replica directory must contain md.tpr.

Completed simulations (md.gro exists) are skipped.
Interrupted simulations (md.cpt exists) are resumed.
Other simulations are started from md.tpr.

Each simulation uses one GROMACS thread and GPU 0.
EOF
}

# Print an error message and exit with a failure status.
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --jobs)
            [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || \
                die "--jobs requires a positive integer."
            jobs="$2"
            shift 2;;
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

system_root="${PROJECT_ROOT}/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007/wt_cpx/bent_helix/"
[[ -d "$system_root" ]] || die "Missing directory: $system_root"
system_root="$(cd -- "$system_root" && pwd)"
if [[ -z "$output_root" ]]; then
    output_root="$system_root"
elif [[ "$output_root" != /* ]]; then
    output_root="$PWD/$output_root"
fi
shopt -s nullglob
systems=()
for system in "$system_root"/*; do
    [[ -d "$system" ]] || continue
    systems+=("$system")
done
[[ ${#systems[@]} -gt 0 ]] || die "No membrane directories in $system_root"

# Preflight the entire batch before creating any outputs.
# Preflight the entire batch before starting any simulations.
for system in "${systems[@]}"; do
    for replica in 1 2 3; do

        destination="$output_root/${system#"$system_root"/}/R$replica"

        # Verify replica directory.
        [[ -d "$destination" && -r "$destination" ]] || \
            die "Missing or unreadable replica directory: $destination"

        # Verify production input.
        [[ -s "$destination/md.tpr" && -r "$destination/md.tpr" ]] || \
            die "Missing, empty, or unreadable md.tpr: $destination/md.tpr"

    done
done
if ! "$dry_run"; then
    command -v gmx >/dev/null 2>&1 || die "gmx is not on PATH."
fi

pids=()
running_dirs=()
failed=0

# Wait for all processes in the current batch.
# Wait for active simulations, count failures and clear the batch.
wait_batch() {
    local i

    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            printf 'FAILED: %s\n' "${running_dirs[$i]}" >&2
            failed=$((failed + 1))
        else
            printf 'FINISHED: %s\n' "${running_dirs[$i]}"
        fi
    done

    pids=()
    running_dirs=()
    job_count=0
}

job_count=0
for system in "${systems[@]}"; do
    for replica in 1 2 3; do
        destination="$output_root/${system#"$system_root"/}/R$replica"

        # Skip completed simulations.
        if [[ -s "$destination/md.gro" && -r "$destination/md.gro" ]]; then
            printf 'SKIP (completed): %s\n' "$destination"
            continue
        fi

        command=(
            gmx mdrun
            -v
            -deffnm md
            -nt 1
            -gpu_id 0
            -pin on
            -pinoffset "$job_count"
        )

        # Resume if checkpoint exists.
        if [[ -s "$destination/md.cpt" && -r "$destination/md.cpt" ]]; then
            command+=(
                -cpi md.cpt
            )
            printf 'RESUME: %s\n' "${destination#"$output_root"/}"
        else
            printf 'START: %s\n' "${destination#"$output_root"/}"
        fi

        # Dry run
        if "$dry_run"; then
            printf '(cd %q && ' "${destination#"$output_root"/}"
            printf '%q ' "${command[@]}"
            printf '>> mdrun.log 2>&1)\n'

            job_count=$((job_count + 1))
            if (( job_count >= jobs )); then
                job_count=0
            fi

            continue
        fi

        # Launch simulation in background.
        (
            cd -- "$destination"
            "${command[@]}"
        ) >> "$destination/mdrun.log" 2>&1 &

        pids+=("$!")
        running_dirs+=("$destination")
        job_count=$((job_count + 1))

        printf 'LAUNCHED: %s (PID %s)\n' "${destination#"$output_root"/}" "$!"

        # Wait when maximum concurrency is reached.
        if (( ${#pids[@]} >= jobs )); then
            wait_batch
        fi

    done
done

# Wait for remaining simulations.
wait_batch

if (( failed > 0 )); then
    die "$failed simulation(s) failed."
fi

printf '\nSuccess! (dry-run: %s).\n' "$dry_run"