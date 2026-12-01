#!/bin/bash
#SBATCH -J gcmpnn_retune          # Job name
#SBATCH -o gcmpnn_retune.%j.out   # Stdout (%j expands to jobID)
#SBATCH -e gcmpnn_retune.%j.err   # Stderr
#SBATCH -p gpu-a100-small         # One A100 per job
#SBATCH -N 1                      # Number of nodes
#SBATCH --ntasks=1                # Total MPI tasks
#SBATCH -t 48:00:00               # Wall time hh:mm:ss
#SBATCH -A <allocation>           # Allocation: set your own

# Re-tunes one case (a corrected-Pc case flagged by summarize_batch1.py, or a
# d-only / Vd-only ablation), then trains the final model with the new settings
# and scores it on the held-out gas. Submit one job per case:
#   sbatch job_hpo.slurm Full N2
#   sbatch job_hpo.slurm Kinetic_d CO2
#   sbatch job_hpo.slurm Kinetic_d_Pc all6   (six-gas search, then the hydrocarbon test)
# Trials default to the original count (150 for Full, 75 otherwise);
# a third argument sets another count. On a full node (sbatch -p gpu-a100 ...)
# the 8 workers are spread over its 3 GPUs.
# A job stopped at 48 h resumes from its journal when submitted again.

EXP=${1:?give the descriptor set and gas, e.g. sbatch job_hpo.slurm Full N2}
GAS=${2:?give the held-out gas, e.g. sbatch job_hpo.slurm Full N2}
NWORK=${NWORK:-8}
NTRIALS=${3:-}
if [ -z "$NTRIALS" ]; then
    [ "$EXP" = "Full" ] && NTRIALS=150 || NTRIALS=75
fi
export BUNDLE=${BUNDLE:-$SLURM_SUBMIT_DIR}
export RUN_ROOT=${RUN_ROOT:-$SCRATCH/gcmpnn_revision}
export RESULTS_DIR=${RESULTS_DIR:-$WORK/gc_mpnn/revision_runs/results}
STUDY_DIR=$RUN_ROOT/retune_${EXP}_${GAS}_study
mkdir -p "$STUDY_DIR" "$RESULTS_DIR"

module purge
module load cuda/12.2
source ~/miniconda3/etc/profile.d/conda.sh
conda activate poly_net
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

NGPU=$(nvidia-smi -L | grep -c '^GPU')
echo "Job $SLURM_JOB_ID on $(hostname): $(nproc) cores, $NGPU GPU(s); $EXP / $GAS, $NTRIALS trials, $NWORK workers"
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
nvidia-smi dmon -s um -d 60 > "$STUDY_DIR/gpu_dmon_$SLURM_JOB_ID.log" 2>&1 &
DMON=$!

cd "$BUNDLE"
# A resumed study may hold trials a killed job left running; mark them failed first
python -u hpo_parallel.py cleanup --experiment "$EXP" --test-gas "$GAS" --study-dir "$STUDY_DIR"
pids=()
for i in $(seq 0 $((NWORK - 1))); do
    # Worker i on GPU i mod NGPU (with one GPU, leave the device as Slurm set it)
    GPU_ENV=$([ "$NGPU" -gt 1 ] && echo "CUDA_VISIBLE_DEVICES=$((i % NGPU))")
    env $GPU_ENV python -u hpo_parallel.py worker --experiment "$EXP" --test-gas "$GAS" \
        --n-trials "$NTRIALS" --study-dir "$STUDY_DIR" --worker-id "$i" \
        > "$STUDY_DIR/worker_${i}_$SLURM_JOB_ID.log" 2>&1 &
    pids+=($!)
    sleep 2   # stagger start-up so workers do not race to create the study
done
wait "${pids[@]}"

python -u hpo_parallel.py finalize --experiment "$EXP" --test-gas "$GAS" --study-dir "$STUDY_DIR"

# Final training and test, exactly like the batch 1 tasks but with the new settings
# (all6: train on the six gases and test on the hydrocarbons)
if [ "$GAS" = "all6" ]; then
    bash run_one.sh "retune_${EXP}_${GAS}" --mode allsix --experiment "$EXP" \
        --params "$STUDY_DIR/${EXP}_${GAS}_best_params.json" --seed 42
else
    bash run_one.sh "retune_${EXP}_${GAS}" --mode logo --experiment "$EXP" --test-gas "$GAS" \
        --params "$STUDY_DIR/${EXP}_${GAS}_best_params.json" --seed 42
fi

kill $DMON 2>/dev/null
[ -n "$CUDA_MPS_PIPE_DIRECTORY" ] && echo quit | nvidia-cuda-mps-control

tar -czf "$RESULTS_DIR/gcmpnn_retune_${EXP}_${GAS}_$SLURM_JOB_ID.tar.gz" -C "$RUN_ROOT" \
    "retune_${EXP}_${GAS}_study" "retune_${EXP}_${GAS}"
echo "Results: $RESULTS_DIR/gcmpnn_retune_${EXP}_${GAS}_$SLURM_JOB_ID.tar.gz"
