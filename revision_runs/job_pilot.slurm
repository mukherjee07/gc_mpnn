#!/bin/bash
#SBATCH -J gcmpnn_pilot           # Job name
#SBATCH -o gcmpnn_pilot.%j.out    # Stdout (%j expands to jobID)
#SBATCH -e gcmpnn_pilot.%j.err    # Stderr
#SBATCH -p gpu-a100-small         # One A100 per job
#SBATCH -N 1                      # Number of nodes
#SBATCH --ntasks=1                # Total MPI tasks
#SBATCH -t 01:00:00               # Wall time hh:mm:ss
#SBATCH -A <allocation>           # Allocation: set your own

# Checks every code path on the cluster and measures how well runs pack:
#   1. one CO2 kinetic run alone (5 epochs)
#   2. eight CO2 kinetic runs at once (5 epochs each)
#   3. one Full run and one all-six-gas run (2 epochs each)
# If the packed runs take about as long as the single run, 8 per GPU is safe.

export BUNDLE=${BUNDLE:-$SLURM_SUBMIT_DIR}
export RUN_ROOT=${RUN_ROOT:-$SCRATCH/gcmpnn_revision_pilot}
mkdir -p "$RUN_ROOT"

module purge
module load cuda/12.2
source ~/miniconda3/etc/profile.d/conda.sh
conda activate poly_net
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "Job $SLURM_JOB_ID on $(hostname): $(nproc) cores"
nvidia-smi

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then
    echo "MPS started"
else
    echo "MPS not available, continuing without it"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
fi
nvidia-smi dmon -s um -d 10 > "$RUN_ROOT/gpu_dmon_$SLURM_JOB_ID.log" 2>&1 &
DMON=$!

cd "$BUNDLE"
grep -v '^#' tasks_pilot.txt > /tmp/pilot_$SLURM_JOB_ID.txt
echo "== 1. single run";  t=$(date +%s)
sed -n 1p /tmp/pilot_$SLURM_JOB_ID.txt   | xargs -L 1 bash run_one.sh
echo "   wall $(( $(date +%s) - t )) s"
echo "== 2. eight runs at once"; t=$(date +%s)
sed -n 2,9p /tmp/pilot_$SLURM_JOB_ID.txt | xargs -P 8 -L 1 bash run_one.sh
echo "   wall $(( $(date +%s) - t )) s"
echo "== 3. other code paths"
sed -n '10,$p' /tmp/pilot_$SLURM_JOB_ID.txt | xargs -P 2 -L 1 bash run_one.sh

kill $DMON 2>/dev/null
[ -n "$CUDA_MPS_PIPE_DIRECTORY" ] && echo quit | nvidia-cuda-mps-control
grep -h "wall_time_s" "$RUN_ROOT"/*/metrics.json
