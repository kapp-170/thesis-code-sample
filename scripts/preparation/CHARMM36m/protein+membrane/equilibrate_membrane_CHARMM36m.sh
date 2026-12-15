#!/usr/bin/env bash
# Minimize and equilibrate one CHARMM36m membrane system through six equilibration stages. Write GROMACS run inputs, coordinates, trajectories, energies and logs.

# Execution notes and configuration
set -euo pipefail
# Run from the simulation directory, passing a path relative to project mdp/.
# Usage: bash /path/to/scripts/preparation/CHARMM36m/protein+membrane/equilibrate_membrane_CHARMM36m.sh
# --mdp path/to/mdp; Add --eq-only to skip minimization
# Reads input.gro, topol.top and index.ndx; writes em and eq_1 through eq_6.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"

mdp=""
system_dir="$PWD"
output_dir="$PWD"

init=input
rest_prefix=input
topol_prefix=topol
mini_prefix=em
equi_prefix=eq_%d

equilibration_only=false

# Print an error message and exit with a failure status.
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
# Command-line argument parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mdp)
            [[ $# -ge 2 && -n "$2" ]] || die "$1 requires a directory."
            mdp="$2";
            shift 2 ;;
        --output-dir)
            [[ $# -ge 2 && -n "$2" ]] || die "$1 requires a directory."
            output_dir="$2";
            custom_output=true;
            shift 2 ;;
        --init)
            [[ $# -ge 2 && -n "$2" ]] || die "$1 requires a filename prefix."
            init="$2";
            shift 2 ;;
        --eq-only) equilibration_only=true; shift ;;
        *) die "Unknown argument: $1" ;;
    esac
done
if "$custom_output"; then
    mkdir -p "$output_dir"
    output_dir="$(cd -- "$output_dir" && pwd)"
    system_dir="$(dirname -- "$output_dir")"
fi

[[ -n "$mdp" ]] || die "Required argument: --mdp <directory>"
mdp_path="$PROJECT_ROOT/mdp/$mdp"
[[ -d "$mdp_path" ]] || die "MDP directory not found: $mdp_path"

parameters=(eq_1 eq_2 eq_3 eq_4 eq_5 eq_6)
if ! "$equilibration_only"; then
    parameters=(em "${parameters[@]}")
fi

for parameter in "${parameters[@]}"; do
    [[ -r "$mdp_path/${parameter}.mdp" ]] ||
        die "Missing or unreadable parameter file: $mdp_path/${parameter}.mdp"
done

# Minimization
# In the case that there is a problem during minimization using a single precision of GROMACS, please try to use
# a double precision of GROMACS only for the minimization step.
if ! "$equilibration_only"; then
    gmx_d grompp \
    -f "${mdp_path}/${mini_prefix}.mdp" \
    -o "${output_dir}/${mini_prefix}.tpr" \
    -c "${output_dir}/${init}.gro" \
    -r "${output_dir}/${init}.gro" \
    -p "${system_dir}/${topol_prefix}.top" \
    -n "${system_dir}/index.ndx"

    gmx_d mdrun -v -deffnm "${output_dir}/${mini_prefix}" -nt 8 -pin on
fi

# Equilibration
cnt=1
cntmax=6

while (( cnt <= cntmax )); do
    pcnt=$((cnt - 1))
    printf -v istep "$equi_prefix" "$cnt"
    printf -v pstep "$equi_prefix" "$pcnt"
    if (( cnt == 1 )); then
        if ! "$equilibration_only"; then
            pstep="$mini_prefix";
        else
            pstep="$init";
        fi
    fi

    gmx grompp \
        -f "${mdp_path}/${istep}.mdp" \
        -o "${output_dir}/${istep}.tpr" \
        -c "${output_dir}/${pstep}.gro" \
        -r "${output_dir}/${init}.gro" \
        -p "${system_dir}/${topol_prefix}.top" \
        -n "${system_dir}/index.ndx"

    gmx mdrun -v -deffnm "${output_dir}/${istep}" -nt 8 -gpu_id 0 -pin on

    cnt=$((cnt + 1))
done