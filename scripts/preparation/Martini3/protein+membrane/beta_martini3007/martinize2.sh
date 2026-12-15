#!/bin/bash
# Convert oriented atomistic proteins to Martini coarse-grained models. Write protein PDB structures, topologies and topology include files.

# Execution notes and configuration
set -euo pipefail

# Resolve inputs relative to this script, regardless of the working directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." && pwd)"
TOPPAR_ROOT="${PROJECT_ROOT}/toppar/Martini3/M3_alpha_0.3.3/M3-Protein-Taskforce-alpha03x/top/ProteinModels/Alpha_0.3.3"

input_dir="${PROJECT_ROOT}/molecules/CHARMM36m/protein+membrane"
output_dir="${PROJECT_ROOT}/simulations/Martini3/protein+membrane/unstrained_membrane/beta_martini3007"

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
        martinize2 \
            -f "${input}" \
            -x "${protein}_cg.pdb" \
            -o "${protein}_only.top" \
            -dssp \
            -elastic -ef 700 -eu 0.85 -eb CA \
            -p backbone \
            -ff martini3007 \
            -ff-dir "${TOPPAR_ROOT}/force_fields/" \
            -map-dir "${TOPPAR_ROOT}/mappings/" \
            -noscfix \
            -resid input \
            -cter COOH-ter
    )
done