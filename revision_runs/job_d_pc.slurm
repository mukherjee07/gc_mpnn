#!/bin/bash
#SBATCH -J gcmpnn_dpc             # Job name
#SBATCH -o gcmpnn_dpc.%j.out      # Stdout (%j expands to jobID)
#SBATCH -e gcmpnn_dpc.%j.err      # Stderr
#SBATCH -p gpu-a100-small         # One A100 per job
#SBATCH -N 1                      # Number of nodes
#SBATCH --ntasks=1                # Total MPI tasks
#SBATCH -t 48:00:00               # Wall time hh:mm:ss
#SBATCH -A <allocation>           # Allocation: set your own

# Every d + Pc (Kinetic_d_Pc) run on one A100. The six held-out-gas searches (NWORK
# workers each) and the six-gas search (NWORK6 workers, since it is the slowest) start
# together, 75 trials each as in job_hpo.slurm. As soon as a search finishes, its final
# run (seed 42) and its seeds 1-4 follow (two at a time), so the GPU stays full without
# waiting for the slowest search.
# Submit:   sbatch job_d_pc.slurm
# Options:  sbatch job_d_pc.slurm 2 4   (workers per held-out-gas search, for the six-gas search)
# A job stopped at 48 h resumes when submitted again: the studies continue from their
# journals and finished runs are skipped.

NWORK=${1:-2}
NWORK6=${2:-4}
NTRIALS=75
EXP=Kinetic_d_Pc
CASES="all6 CO2 He H2 N2 O2 CH4"   # the six-gas search is the slowest, so it starts first
export BUNDLE=${BUNDLE:-$SLURM_SUBMIT_DIR}
export RUN_ROOT=${RUN_ROOT:-$SCRATCH/gcmpnn_revision}
export RESULTS_DIR=${RESULTS_DIR:-$WORK/gc_mpnn/revision_runs/results}
mkdir -p "$RUN_ROOT" "$RESULTS_DIR"

module purge
module load cuda/12.2
source ~/miniconda3/etc/profile.d/conda.sh
conda activate poly_net
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "Job $SLURM_JOB_ID on $(hostname): $(nproc) cores; $EXP, searches: $CASES, $NWORK workers each ($NWORK6 for all6), $NTRIALS trials"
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
nvidia-smi dmon -s um -d 60 > "$RUN_ROOT/gpu_dmon_$SLURM_JOB_ID.log" 2>&1 &
DMON=$!

cd "$BUNDLE"
PROGRESS="$RUN_ROOT/progress_$SLURM_JOB_ID.txt"

# One case: search -> finalize -> final run (seed 42) -> seeds 1-4
run_case() {
    local gas=$1
    local study="$RUN_ROOT/retune_${EXP}_${gas}_study"
    local params="$study/${EXP}_${gas}_best_params.json"
    local nw=$NWORK
    [ "$gas" = "all6" ] && nw=$NWORK6
    mkdir -p "$study"
    echo "start $gas search ($nw workers)"
    # A resumed study may hold trials a killed job left running; mark them failed first
    python -u hpo_parallel.py cleanup --experiment "$EXP" --test-gas "$gas" --study-dir "$study" \
        > "$study/cleanup_$SLURM_JOB_ID.log" 2>&1
    local pids=()
    for i in $(seq 0 $((nw - 1))); do
        python -u hpo_parallel.py worker --experiment "$EXP" --test-gas "$gas" \
            --n-trials "$NTRIALS" --study-dir "$study" --worker-id "$i" \
            > "$study/worker_${i}_$SLURM_JOB_ID.log" 2>&1 &
        pids+=($!)
        sleep 2   # stagger start-up so workers do not race to create the study
    done
    wait "${pids[@]}"
    python -u hpo_parallel.py finalize --experiment "$EXP" --test-gas "$gas" --study-dir "$study" \
        > "$study/finalize_$SLURM_JOB_ID.log" 2>&1
    if [ ! -f "$params" ]; then
        echo "FAIL $gas search: no $params (see $study/*_$SLURM_JOB_ID.log)"
        return
    fi
    echo "done  $gas search"
    if [ "$gas" = "all6" ]; then
        bash run_one.sh "retune_${EXP}_all6" --mode allsix --experiment "$EXP" --params "$params" --seed 42
        grep "^seeds_allsix_${EXP}_s" tasks_d_pc_seeds.txt | xargs -P 2 -L 1 bash run_one.sh
    else
        bash run_one.sh "retune_${EXP}_${gas}" --mode logo --experiment "$EXP" --test-gas "$gas" \
            --params "$params" --seed 42
        grep "^seeds_${EXP}_${gas}_s" tasks_d_pc_seeds.txt | xargs -P 2 -L 1 bash run_one.sh
    fi
}

CASE_PIDS=()
for gas in $CASES; do
    run_case "$gas" >> "$PROGRESS" 2>&1 &
    CASE_PIDS+=($!)
    sleep 5   # stagger the searches' start-up
done
# Wait for the cases only: a bare wait would also wait for nvidia-smi dmon, which never exits
wait "${CASE_PIDS[@]}"

kill $DMON 2>/dev/null
[ -n "$CUDA_MPS_PIPE_DIRECTORY" ] && echo quit | nvidia-cuda-mps-control
cat "$PROGRESS"
echo "Runs with DONE: $(ls -d "$RUN_ROOT"/retune_${EXP}_*/DONE "$RUN_ROOT"/seeds_*${EXP}_*/DONE 2>/dev/null | wc -l) of 35"

# One archive with the d + Pc folders only
cd "$RUN_ROOT"
tar -czf "$RESULTS_DIR/gcmpnn_d_pc_$SLURM_JOB_ID.tar.gz" \
    $(ls -d retune_${EXP}_* seeds_*${EXP}_* 2>/dev/null) "progress_$SLURM_JOB_ID.txt" "gpu_dmon_$SLURM_JOB_ID.log"
echo "Results: $RESULTS_DIR/gcmpnn_d_pc_$SLURM_JOB_ID.tar.gz"
