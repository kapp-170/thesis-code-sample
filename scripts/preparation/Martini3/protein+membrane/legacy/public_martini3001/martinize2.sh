#!/bin/bash
# Convert oriented atomistic proteins to Martini coarse-grained models. Write protein PDB structures, topologies and topology include files.

# Execution notes and configuration
set -euo pipefail

# Resolve inputs relative to this script, regardless of the working directory.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_dir}/../../../.." && pwd)"
input_dir="${project_root}/molecules/CHARMM36m/protein+membrane"
output_dir="${project_root}/simulations/Martini3/protein+membrane"
if [[ ! -d "${input_dir}" ]]; then
    printf 'Input directory does not exist: %s\n' "${input_dir}" >&2
    exit 1
fi

shopt -s nullglob
protein_dirs=("${output_dir}"/*/)
if (( ${#protein_dirs[@]} == 0 )); then
    printf 'No protein output directories found in: %s\n' "${output_dir}" >&2
    exit 1
fi

# Running this script writes coarse-grained structures and topologies into each
# protein directory. Keep topology include files separate for each protein.
for protein_dir in "${protein_dirs[@]}"; do
    protein="$(basename -- "${protein_dir}")"
    input="${input_dir}/${protein}_oriented.pdb"
    if [[ ! -f "${input}" ]]; then
        printf 'Missing input: %s\n' "${input}" >&2
        exit 1
    fi

    printf 'Martinizing %s\n' "${protein}"
    (
        cd -- "${protein_dir}"
        martinize2 -f "${input}" \
            -x "${protein}_cg.pdb" -o "${protein}_only.top" \
            -ff martini3001 -p backbone -dssp -elastic -el 0 -eu 0.85 -cter COOH-ter
    )
done
