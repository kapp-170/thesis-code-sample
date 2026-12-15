#!/bin/bash
# Run or resume WT complexin replicas sequentially with local GROMACS. Write production trajectories, coordinates, checkpoints, energies and logs for each replica.

# Execution notes and configuration
# Run WT replicas R1-R5 sequentially using local GROMACS.
# Reads md.tpr, resumes md.cpt when present and skips replicas with md.gro.
# Optional first argument: simulation directory; defaults to this checkout.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
SIMULATION_DIR="${1:-$PROJECT_ROOT/simulations/CHARMM36m/protein/wt_cpx}"
cd -- "$SIMULATION_DIR" || exit 1


# Loop through replicas 1 to 5
for i in {1..5}; do

    # Define replica directory
    DIR="R${i}"

    echo "================================"
    echo "Processing $DIR"
    echo "================================"
    
    cd "$DIR"

    # Check if the input .tpr file exists
    if [[ ! -f "md.tpr" ]]; then
        echo "ERROR: No .tpr file found in $DIR"
        exit 1
    fi

    # Check if simulation already finished
    if [[ -f "md.gro" ]]; then
        echo "Simulation in $DIR already completed. Skipping..."
        cd ..
        continue
    fi

    # Check if checkpoint file exists
    if [[ -f "md.cpt" ]]; then

        echo "Checkpoint found in $DIR"
        echo "Resuming simulation..."

        gmx mdrun -v -deffnm md -nt 6 -gpu_id 0 -pin on -cpi md.cpt

    else

        echo "No checkpoint found in $DIR"
        echo "Starting simulation from beginning..."

        gmx mdrun -v -deffnm md -nt 6 -gpu_id 0 -pin on

    fi

    cd ..

    echo "Finished $DIR"
    echo ""

done

echo "All replicas completed!"

