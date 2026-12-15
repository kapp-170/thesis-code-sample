#!/bin/bash
# Run or resume membrane orientation-control replicas as a Slurm array. Write production trajectories, coordinates, checkpoints, energies and logs in each replica directory.

# Execution notes and configuration
#SBATCH --job-name=cpx_a8e_PM
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=59G
#SBATCH --time=120:00:00
#SBATCH --array=1-3

# Each GPU4-node provides 64 cores and 236 GB of reservable memory.
# Placement of GPU jobs is more efficient, if jobs do not request more than a quarter of these ressources per GPU. 

# For small to medium cases the A40 will often outperform the A100. Availability of A40 will also generally be better.
# Benchmarks: https://hpc.fau.de/2022/02/10/gromacs-performance-on-different-gpu-types/

# Runtime environment
module load chem/gromacs/2025.2-cuda-12.9

# OMP_NUM_THREADS=1 is the default on Helix. It needs to be overriden for GROMACS. Using '-ntomp' is not necessary.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

#Enable the usage of the CUDA graphs feature: https://developer.nvidia.com/blog/a-guide-to-cuda-graphs-in-gromacs-2023/
export GMX_CUDA_GRAPH=1

# Determine the GROMACS configuration
# https://manual.gromacs.org/documentation/current/user-guide/mdrun-performance.html
export OPTIONS="-v -nb gpu -bonded gpu -pin on"

# Slurm spools this script; paths must refer to the simulation data directory.
# Optional first argument: system directory containing R1-R3.
# Otherwise submit from that directory (or use sbatch --chdir).
SIMULATION_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$SIMULATION_DIR" || exit 1
cd -- "R${SLURM_ARRAY_TASK_ID:?Slurm array task ID is required}" || exit 1

gmx mdrun -deffnm md -cpi md.cpt -ntmpi ${SLURM_NTASKS} ${OPTIONS} -maxh 120
