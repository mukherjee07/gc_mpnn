#!/bin/bash
#SBATCH -J gcmpnn_s3              # Job name
#SBATCH -o gcmpnn_s3.%j.out       # Stdout (%j expands to jobID)
#SBATCH -e gcmpnn_s3.%j.err       # Stderr
#SBATCH -p rtx-small              # Stampede3 virtual node: 2 RTX PRO 6000 Blackwell (96 GB), 28 cores
#SBATCH -N 1                      # Number of nodes
#SBATCH --ntasks=1                # Total MPI tasks
#SBATCH -t 12:00:00               # Wall time hh:mm:ss
#SBATCH -A <allocation>           # Allocation: set your own

# Stampede3 version of job_gpu.slurm (same runner: run_one.sh, NPAR runs per GPU, finished
# tasks skipped, one tar.gz in RESULTS_DIR). On Stampede3, conda is in ~/miniconda3 and no CUDA
# module is loaded (there is no cuda/12.2; the poly_net torch carries its own CUDA).
#
# Submit from this folder (the bundle: run_task.py, gcmpnn_core.py, run_one.sh, params/, data/):
#   sbatch job_stampede3.slurm tasks_seeds_sets.txt         (8 runs per GPU, 16 on the node)
#   sbatch -p amd-rtx job_stampede3.slurm tasks_seeds_sets.txt 8   (8-GPU node, 2 jobs per user)
# Resubmitting the same list continues it, since tasks with DONE are skipped.

TASKS=${1:-tasks_seeds_sets.txt}
NPAR=${2:-8}
export BUNDLE=${BUNDLE:-$SLURM_SUBMIT_DIR}
export RUN_ROOT=${RUN_ROOT:-$SCRATCH/gcmpnn_revision}
export RESULTS_DIR=${RESULTS_DIR:-$WORK/gc_mpnn/revision_runs/results}
mkdir -p "$RUN_ROOT" "$RESULTS_DIR"

module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate poly_net
echo "Python: $(which python) ($(python --version 2>&1))"

# Stop before any task starts if the environment lacks a package or a GPU
python - <<'EOF' || { echo "ERROR: environment check failed" >&2; exit 1; }
import torch, torch_geometric, rdkit, optuna, sklearn, scipy, pandas
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), torch_geometric {torch_geometric.__version__}, "
      f"rdkit {rdkit.__version__}, optuna {optuna.__version__}")
assert torch.cuda.is_available(), "no CUDA device visible"
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
EOF

# One thread per run so 16 runs do not oversubscribe the 28 cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

NGPU=$(nvidia-smi -L | grep -c '^GPU')
echo "Job $SLURM_JOB_ID on $(hostname): $(nproc) cores, $NGPU GPU(s), tasks=$TASKS, npar=$NPAR per GPU"
echo "Bundle: $BUNDLE   Outputs: $RUN_ROOT   Archive: $RESULTS_DIR"
nvidia-smi

# NVIDIA MPS lets the runs share each GPU concurrently instead of time-slicing
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d; then
    echo "MPS started"
else
    echo "MPS not available, continuing without it"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
fi

# GPU utilization and memory every 60 s, to check the packing level
nvidia-smi dmon -s um -d 60 > "$RUN_ROOT/gpu_dmon_$SLURM_JOB_ID.log" 2>&1 &
DMON=$!

cd "$BUNDLE"
LIST="$RUN_ROOT/tasks_$SLURM_JOB_ID.txt"
PROGRESS="$RUN_ROOT/progress_$SLURM_JOB_ID.txt"
grep -v -e '^#' -e '^$' "$TASKS" > "$LIST"
# One xargs per GPU, NPAR runs at a time on each, lines dealt round-robin over the GPUs
GPU_PIDS=()
for g in $(seq 0 $((NGPU - 1))); do
    (
        [ "$NGPU" -gt 1 ] && export CUDA_VISIBLE_DEVICES=$g
        awk -v n="$NGPU" -v g="$g" 'NR % n == (g + 1) % n' "$LIST" |
            xargs -P "$NPAR" -L 1 bash run_one.sh >> "$PROGRESS"
    ) &
    GPU_PIDS+=($!)
done
# Wait for the runs only: a bare wait would also wait for nvidia-smi dmon, which never exits
wait "${GPU_PIDS[@]}"
cat "$PROGRESS"

kill $DMON 2>/dev/null
[ -n "$CUDA_MPS_PIPE_DIRECTORY" ] && echo quit | nvidia-cuda-mps-control

# One archive in $RESULTS_DIR (one file against the $WORK quota); outputs stay in $SCRATCH
n_done=$(find "$RUN_ROOT" -maxdepth 2 -name DONE | wc -l)
echo "Tasks with DONE: $n_done"
tar -czf "$RESULTS_DIR/gcmpnn_revision_results_s3_$SLURM_JOB_ID.tar.gz" -C "$RUN_ROOT" .
echo "Results: $RESULTS_DIR/gcmpnn_revision_results_s3_$SLURM_JOB_ID.tar.gz"
