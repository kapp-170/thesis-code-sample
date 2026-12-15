#!/bin/bash
# Run or resume six Martini3 membrane replicas together through Slurm and GROMACS multidir. Write production run files in each replica directory and Slurm output logs.

# Execution notes and configuration
#SBATCH --job-name=a8e_cpx_CG
#SBATCH --account=iavm1
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=6
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
set -e
# Runtime environment
module purge all
module load Stages/2026
module load GCC/14.3.0
module load ParaStationMPI/5.13.0-1-mt
module load GROMACS/2025.4-CUDA-12
# JSC workaround for collective I/O hangs in ParaStationMPI 5.13.0.
# This workaround is unnecessary with the fixed 5.13.1-1 release.
export PSP_UCC=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
# Slurm spools this script; paths must refer to the simulation data directory.
# Optional first argument: protein directory containing composition/R1-R3.
# Otherwise submit from that directory (or use sbatch --chdir).
SIMULATION_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$SIMULATION_DIR" || exit 1
shopt -s nullglob
dirs=( */R[123]/ )
if (( ${#dirs[@]} != 6 )); then
    echo "Expected six composition/R1-R3 folders; found ${#dirs[@]}." >&2
    exit 1
fi
for dir in "${dirs[@]}"; do
    if [[ ! -r "${dir}md.tpr" ]]; then
        echo "Missing or unreadable input: ${dir}md.tpr" >&2
        exit 1
    fi
done
printf 'Simulation directory: %s\n' "${dirs[@]}"
# Six MPI ranks split across six simulations: one rank and eight threads each.
# Slurm assigns disjoint CPU sets; GROMACS leaves affinity to Slurm.
srun gmx_mpi mdrun -v -multidir "${dirs[@]}" \
    -deffnm md -ntomp "$OMP_NUM_THREADS" -pin on \
    -cpi md.cpt -maxh 24 
