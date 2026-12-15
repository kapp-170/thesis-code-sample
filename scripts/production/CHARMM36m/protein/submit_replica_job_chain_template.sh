#!/bin/bash
# Submit seven dependent Slurm replica arrays for protein production simulations. Print submitted job IDs; the scheduled jobs write simulation outputs.

# Execution notes and configuration
# Submit seven Slurm arrays with afterany dependencies, each covering R1-R5.
# Optional first argument: simulation directory; defaults to this checkout.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../../../.." && pwd)"
SIMULATION_DIR="${1:-$PROJECT_ROOT/simulations/CHARMM36m/protein/a8e_cpx}"
cd -- "$SIMULATION_DIR" || exit 1

NJOBS=7
SCRIPT="$SCRIPT_DIR/run_replica_array.sh"

# Submit first job
JOBID=$(sbatch --parsable "$SCRIPT")
echo "Submitted job 1: $JOBID"

# Submit remaining jobs with dependencies
for ((i=2; i<=NJOBS; i++)); do
    JOBID=$(sbatch --parsable --dependency=afterany:${JOBID} "$SCRIPT")
    echo "Submitted job $i: $JOBID"
done
