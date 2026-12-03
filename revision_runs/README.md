# GC-MPNN revision runs

Runs for Referee Comments 1.2, 1.3, 2.3, 3.2 and 3.4 on Lonestar6 `gpu-a100-small`.
The GC-MPNN runs have no Optuna stage: they use the hyperparameters
saved from the original Bayesian optimization. The fingerprint-MLP baseline is new, so it
gets its own nested-LOGO search (75 trials per held-out gas).

## What is in here

| File | Purpose |
| --- | --- |
| `gcmpnn_core.py` | Model and training code copied unchanged from `hyper_opt/gnn_logo_optuna.py`. Only the settings differ: N2 Pc = 33.98 bar, `NUM_WORKERS = 0`, and the ablation descriptor sets. |
| `final_test_evaluation.py` | Unchanged copy of `final_test/final_test_evaluation.py` (hydrocarbon test). |
| `run_task.py` | Runs one task: `--mode logo` (train on five gases, test on the sixth), `--mode allsix` (train on six gases, test on the MSA hydrocarbons) or `--mode fpmlp` (fingerprint-MLP baseline). |
| `fp_mlp.py` | Fingerprint-plus-gas baseline (Comment 3.4): GC-MPNN with the graph branch replaced by an MLP on a Morgan fingerprint (radius 2, 2048 bits). Gas encoder, fusion head, loss, training and nested-LOGO search are the same. |
| `run_one.sh` | Runs one task line and skips it if `DONE` already exists. |
| `make_tasks.py` | Writes the task lists below. |
| `tasks_batch1.txt` | 58 tasks: fingerprint-MLP baseline (6), seeds (24 LOGO + 4 six-gas), corrected N2 Pc (18), polymer-only (6). |
| `tasks_optional.txt` | 12 tasks: d-only and Vd-only kinetic ablation (Comment 1.3). |
| `tasks_batch1_with_1.3.txt` | Both lists above in one file (70 tasks). |
| `tasks_batch2.txt` | 76 tasks: hydrocarbon test with d only and Vd only (5 seeds each), d-only held-out-gas seeds 1-4 (24), and each thermodynamic and electrostatic descriptor alone (42). |
| `summarize_batch2.py` | Turns the batch 2 results into the d-only seed, hydrocarbon and single-descriptor tables. |
| `tasks_al_CO2.txt` | 75 tasks: active learning with CO2 held out (random, ensemble and evidential; N = 5-80; 5 paired seeds). |
| `tasks_al_other.txt` | 250 tasks: the same for He, H2, N2, O2 and CH4, random and ensemble. |
| `tasks_al_evidential.txt` | 125 tasks: evidential for He, H2, N2, O2 and CH4. |
| `summarize_al.py` | Active-learning tables: mean and 95% CI over seeds on the fixed test subset, paired difference from random, and the offset / slope correction from the same acquired samples (Comment 3.9). |
| `reference/uncertainty/` | Ensemble and evidential uncertainty scores used to pick samples (see its README). |
| `tasks_pilot.txt` | 11 short tasks (2-5 epochs) for the pilot job. |
| `job_gpu.slurm` | Production job: runs a task list 8 at a time on one A100 with MPS. |
| `job_pilot.slurm` | Optional 1-hour job that checks every code path and measures packing. |
| `summarize_batch1.py` | Turns the batch 1 results into the Comment 2.3, 3.2 and 1.2 tables and lists the cases to re-tune. |
| `hpo_parallel.py` | Re-runs the original hyperparameter search for one case, with 8 workers sharing one Optuna study. |
| `job_hpo.slurm` | One re-tuning job per flagged case: search, then final training and test with the new settings. |
| `job_d_pc.slurm` | Every d + Pc run in one job: seven searches side by side on one GPU, each followed by its final run and seeds 1-4. |
| `tasks_seeds_sets.txt`, `job_stampede3.slurm` | Seeds 1-4 for the Thermodynamic, Thermo + Kinetic, Full, Electrostatic and one-hot sets (120 tasks), plus seed-42 reruns of Electrostatic and one-hot, on Stampede3 `rtx-small` (Comment 2.3). |
| `summarize_seeds_sets.py` | Five-run means of all six descriptor sets (seed 42 + seeds 1-4) for Figure 4, Table 4, SI Table S6, the N2 critical-pressure comparison in the response letter and the nearest-gas figure (writes `summary_seeds_sets/`). Job 3778266 finished 132/132. The seed-42 reruns do not reproduce the original Electrostatic and one-hot runs, because the original script seeds once at import and runs the whole Optuna search before the final training. They are reported as extra runs, not averaged in. |
| `hc_reinfer.py` | Corrects the SMILES of the hydrocarbon test set (Comment 3.6; writes `data/new_test_set_corrected.csv`) and re-runs the hydrocarbon inference of every saved six-gas model, without retraining. `--check` first reproduces the saved predictions with the original SMILES. |
| `hc_summarize.py` | Hydrocarbon metrics, bootstrap intervals, homopolymer / copolymer / salt-complex groups and the polymer-level overlap (Comment 3.5) on the corrected set. |
| `hc_descriptor_transfer.py` | Hydrocarbon parity plots (Figures 9, 10 and S14) and the level analysis for the four gas inputs. The plot style is that of the original hydrocarbon figure (`Figures/7/Figure_8.ipynb`, cell 0). |
| `plot_fig1.py` | Revised Figure 1 (715 polymers). Runs the author's `polymer_dataset_analysis/polymer_classification.ipynb` as written: the classification rules of cell 0 and the plot of cell 1, with only the counts replaced. |
| `plot_fig8_al.py` | Revised Figure 8 (active learning, Comment 3.8) from `summary_al`, in the style of `Figures/8/Figure_8.ipynb`; the meaning of the error bars and open symbols is in the caption. (It was `plot_fig7.py` before the residual figure took that name.) |
| `plot_fig4.py`, `plot_fig5.py`, `plot_fig7.py`, `plot_nearest_gas.py`, `si_regen_figs.py`, `edit_fig3.py` | The revised main-text and SI figures (`edit_fig3.py` replaces three text blocks in the raster Figure 3). Each keeps the style of the author's original notebook: Figure 4 that of the poster version in `Figures/2/Figure2.ipynb` (cell 2, `Figure_4_poster.pdf`: tab10 colours, legend above the axes in two columns with the descriptors of each set; wider, for the full text width, with larger fonts and the legend title at the size of its labels), Figure 5 that of `Figures/4` (run with `--tag Kinetic`; Figure 6 and SI Figure S12 with `--tag '$d$ only'` and `--tag '$d$ + $P_c$'`), Figure 7 the plotting cell of `residual_analysis.ipynb` as written (SI Figure S13, the same plot for the d-only run with seed 42, with `--model d`). |
| `make_revision_tables.py`, `response_line_refs.py` | LaTeX tables of the revised manuscript and SI, and page/line references for the response. |
| `params/` | Saved best hyperparameters for each descriptor set and held-out gas (`*_newsearch.json`: the three new searches with the corrected N2 Pc). |
| `reference/` | Original test predictions behind Figure 4, Table 3 and Table 5 (checked against the published R2). |
| `data/` | The training set and the MSA hydrocarbon test set (same files as the repository). |

Each task writes into `$RUN_ROOT/<task_id>/`: the original prediction CSVs,
`test_predictions_with_smiles.csv`, `metrics.json`, `log.txt` and `DONE`.
LOGO targets are in the raw dataset units, log10(Barrer) - 10; six-gas targets are in log10(Barrer).

## Steps on Lonestar6

1. Copy this folder to Lonestar6 (about 70 files), from the repository root. Replace `<user>`
   with your TACC user name and `<work-dir>` with your `$WORK` on Lonestar6. A dry run first
   (`-n`) copies nothing and lists every file it would write:

   ```bash
   rsync -avn --itemize-changes --exclude fp_baseline_results --exclude '*.log' --exclude __pycache__ revision_runs/ <user>@ls6.tacc.utexas.edu:<work-dir>/gc_mpnn/revision_runs/
   ```

   Then copy for real:

   ```bash
   rsync -av --exclude fp_baseline_results --exclude '*.log' --exclude __pycache__ revision_runs/ <user>@ls6.tacc.utexas.edu:<work-dir>/gc_mpnn/revision_runs/
   ```

2. Check the environment on the login node with a 1-epoch CPU run (about 30 s):

   ```bash
   cd $WORK/gc_mpnn/revision_runs && conda activate poly_net
   BUNDLE=$PWD RUN_ROOT=$SCRATCH/gcmpnn_check bash run_one.sh check_O2 --mode logo --experiment Kinetic --test-gas O2 --params params/Kinetic_O2.json --seed 1 --epochs 1
   tail -3 $SCRATCH/gcmpnn_check/check_O2/log.txt
   ```

3. Submit the production job from inside this folder:

   ```bash
   sbatch job_gpu.slurm
   ```

   This runs all 70 tasks in `tasks_batch1_with_1.3.txt`. Settings go in as arguments, not
   `--export`: `sbatch job_gpu.slurm tasks_batch1.txt` runs only the 58 tasks without the
   Comment 1.3 ablation, and a second argument sets how many runs share the GPU (default 8).

   Batch 2 runs the same way, with a shorter wall time so it can backfill (about 3 h
   with 8 runs per GPU):

   ```bash
   sbatch -t 08:00:00 job_gpu.slurm tasks_batch2.txt
   ```

4. When it ends, the job writes one archive, `revision_runs/results/gcmpnn_revision_results_<jobid>.tar.gz`
   (set `RESULTS_DIR` to send it elsewhere),
   and `$SCRATCH/gcmpnn_revision/progress_<jobid>.txt` lists each task as `done` or `FAIL`.
   If the job hits the 48 h limit, submit it again: finished tasks are skipped.

5. Check `gpu_dmon_<jobid>.log` in `$SCRATCH/gcmpnn_revision`. If GPU use stays low with 8 runs,
   raise the second argument for the next submission.

6. Summarize batch 1 (on LS6 or after copying the archive back):

   ```bash
   python summarize_batch1.py --results $SCRATCH/gcmpnn_revision
   ```

   It prints the seed tables, the corrected-Pc comparison and, for every case whose R2
   moved by more than max(2 x seed SD, 0.05), the `sbatch` line to re-tune it.

7. Re-tune only the flagged cases, one job each (about 6-10 h per case with 8 workers).
   Batch 1 flagged six; the three with N2 held out need no re-tune, because the search
   never sees the held-out gas. The other three, plus the d-only and Vd-only CO2 check:

   ```bash
   sbatch job_hpo.slurm Thermo_and_Kinetic CH4
   sbatch job_hpo.slurm Full O2
   sbatch job_hpo.slurm Full CH4
   sbatch job_hpo.slurm Kinetic_d CO2
   sbatch job_hpo.slurm Kinetic_Vd CO2
   ```

   Extract each `gcmpnn_retune_*.tar.gz` into the batch 2 results folder, then run
   `python summarize_batch2.py --results <folder>`.

8. Active learning (Comment 3.8), three packed jobs that can run side by side
   (about 10 h for CO2, 6 h for random and ensemble on the other five gases, 3 h for
   evidential on the other five):

   ```bash
   sbatch -t 16:00:00 job_gpu.slurm tasks_al_CO2.txt
   sbatch -t 12:00:00 job_gpu.slurm tasks_al_other.txt
   sbatch -t 08:00:00 job_gpu.slurm tasks_al_evidential.txt
   ```

   For each seed, 30% of the held-out gas is a fixed test subset and the rest is the
   acquisition pool, shared by every strategy and budget.

9. d + Pc descriptor set (Kinetic_d_Pc, not a referee request). One job on one A100
   runs everything: seven independent searches (75 trials each, all at the same time,
   two workers each and four for the slower six-gas search), and after each search its final run (seed 42) and seeds 1-4 with
   the hyperparameters it found. `all6` runs the six-gas search of
   `hyper_opt/all_six_gases` and then tests on the hydrocarbons. About 20 h.

   ```bash
   sbatch job_d_pc.slurm
   ```

   Submitting it again continues a job stopped at 48 h. Single cases
   can still run alone with `sbatch job_hpo.slurm Kinetic_d_Pc <gas or all6>`, followed
   by `sbatch job_gpu.slurm tasks_d_pc_seeds.txt` for the seeds.

   Summarize with `python summarize_d_pc.py --results <folder>`. Its inner-validation table
   compares the descriptor sets on the training gases only. Summarize with
   `python summarize_al.py --results <folder>` (the folder also needs the batch 1
   `seeds_Kinetic_*` runs, which give the N = 0 point).

   The study is saved in `$SCRATCH/gcmpnn_revision/retune_<EXP>_<GAS>_study/journal.log`,
   so a job stopped at 48 h continues where it left off when submitted again.

Outputs in `$SCRATCH` are purged after a period without access, so copy the archive back promptly.
