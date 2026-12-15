#!/bin/bash
# Run or resume one protein replica per Slurm array task. Write GROMACS trajectories, coordinates, checkpoints, energies and logs under the replica directory.

# Execution notes and configuration
# Run one replica (R1-R5) in a Slurm array, resuming md.cpt.
# Preserves original cluster modules, resources and 24-hour runtime.
# Optional first argument: simulation directory; defaults to submission directory.
#SBATCH --job-name=cpx_A8E
#SBATCH --account=iavm1
#SBATCH --nodes=1
#SBATCH --hint=nomultithread # turn off SMT
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --array=1-5
#SBATCH --partition=batch


# Slurm spools this script; use submission directory or an explicit argument.
if [[ -n "${1:-}" ]]; then
    cd -- "$1" || exit 1
fi

# load the required modules
# Runtime environment
module purge all
module load Stages/2026
module load GCC/14.3.0
module load OpenMPI/5.0.8
module load nano/8.5
module load ParaStationMPI/5.13.0-1-mt
module load GROMACS/2025.4-CUDA-12

# Enter replica folder R1-R5
FOLDER="R${SLURM_ARRAY_TASK_ID}"
cd "$FOLDER" || { echo "Folder $FOLDER not found"; exit 1; }

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun gmx_mpi mdrun -deffnm md -ntomp ${SLURM_CPUS_PER_TASK} -pin on -v -cpi md.cpt -maxh 24
