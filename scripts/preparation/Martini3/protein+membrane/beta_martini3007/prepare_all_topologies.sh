#!/usr/bin/env bash
# Complete Martini3 Insane topologies across the configured systems. Print topology previews or update the system topology files.

# Execution notes and configuration
# Prepare Martini3 Insane topologies; preview unless --in-place is supplied.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../.." && pwd)"

topology_root="${PROJECT_ROOT}/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007"
write_args=()

# Print command-line usage and workflow details.
usage() {
    cat <<'EOF'
Usage: bash prepare_all_topologies.sh [--root DIRECTORY] [--in-place]

Process DIRECTORY/<protein>/<membrane>/system_insane.top.
Default directory: project simulations/Martini3/protein+membrane.
Preview by default; --in-place rewrites each topology. Stops on the first error;
files already updated are not rolled back. Other topology filenames are ignored.
Uses uv when available, otherwise Conda environment complexin_membrane_binding.
EOF
}

# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            if [[ $# -lt 2 || -z "$2" ]]; then
                printf 'Error: --root requires a directory.\n' >&2
                exit 1
            fi
            topology_root="$2"
            shift 2
            ;;
        --in-place) write_args=(--in-place); shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Error: unknown argument: %s\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done

[[ -d "$topology_root" ]] || { printf 'Error: missing directory: %s\n' "$topology_root" >&2; exit 1; }
topology_root="$(cd -- "$topology_root" && pwd)"
shopt -s nullglob
topologies=("$topology_root"/*/*/system_insane.top)
if [[ ${#topologies[@]} -eq 0 ]]; then
    printf 'Error: no <protein>/<membrane>/system_insane.top files in %s\n' "$topology_root" >&2
    exit 1
fi

if command -v uv >/dev/null 2>&1; then
    runner=(uv run --project "$PROJECT_ROOT")
elif command -v conda >/dev/null 2>&1; then
    runner=(conda run -n complexin_membrane_binding python)
else
    printf 'Error: install uv or make the project Conda environment available.\n' >&2
    exit 1
fi

for topology in "${topologies[@]}"; do
    relative="${topology#"$topology_root"/}"
    protein="${relative%%/*}"
    printf '\nProcessing %s\n' "$topology" >&2
    "${runner[@]}" "$SCRIPT_DIR/prepare_topology.py" \
        "$topology" --protein "$protein" "${write_args[@]}"
done
printf '\nProcessed %s topologies.\n' "${#topologies[@]}" >&2
