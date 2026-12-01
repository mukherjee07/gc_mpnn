#!/bin/bash
#SBATCH -J gcmpnn_rev             # Job name
#SBATCH -o gcmpnn_rev.%j.out      # Stdout (%j expands to jobID)
#SBATCH -e gcmpnn_rev.%j.err      # Stderr
#SBATCH -p gpu-a100-small         # One A100 per job
#SBATCH -N 1                      # Number of nodes
#SBATCH --ntasks=1                # Total MPI tasks
#SBATCH -t 48:00:00               # Wall time hh:mm:ss
#SBATCH -A <allocation>           # Allocation: set your own

# Runs every line of a task list, NPAR at a time on each GPU of the node.
# Submit:   sbatch job_gpu.slurm                        (tasks_batch1_with_1.3.txt, 8 at a time)
# Options:  sbatch job_gpu.slurm tasks_optional.txt 8   (task list, runs per GPU)
# Full node: sbatch -p gpu-a100 job_gpu.slurm tasks_batch2.txt   (3 GPUs, 8 runs on each)
# Finished tasks are skipped, so resubmitting the same list continues it.

TASKS=${1:-tasks_batch1_with_1.3.txt}
NPAR=${2:-8}
export BUNDLE=${BUNDLE:-$SLURM_SUBMIT_DIR}
export RUN_ROOT=${RUN_ROOT:-$SCRATCH/gcmpnn_revision}
export RESULTS_DIR=${RESULTS_DIR:-$WORK/gc_mpnn/revision_runs/results}
mkdir -p "$RUN_ROOT" "$RESULTS_DIR"

module purge
module load cuda/12.2
source ~/miniconda3/etc/profile.d/conda.sh
conda activate poly_net

# One thread per run so 8 runs do not oversubscribe the CPU cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

NGPU=$(nvidia-smi -L | grep -c '^GPU')
echo "Job $SLURM_JOB_ID on $(hostname): $(nproc) cores, $NGPU GPU(s), tasks=$TASKS, npar=$NPAR per GPU"
echo "Bundle: $BUNDLE   Outputs: $RUN_ROOT   Archive: $RESULTS_DIR"
nvidia-smi

# NVIDIA MPS lets the runs share the GPU concurrently instead of time-slicing
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then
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
# One xargs per GPU, NPAR runs at a time on each. Lines are dealt round-robin, so the
# long tasks at the top of the list spread over the GPUs. With one GPU this is the
# whole list, as before.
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
tar -czf "$RESULTS_DIR/gcmpnn_revision_results_$SLURM_JOB_ID.tar.gz" -C "$RUN_ROOT" .
echo "Results: $RESULTS_DIR/gcmpnn_revision_results_$SLURM_JOB_ID.tar.gz"
