#!/usr/bin/env python
"""
Write the task lists for the revision runs (one task per line).

Line format:  <task_id> <run_task.py arguments>
run_one.sh runs a line and skips it when <RUN_ROOT>/<task_id>/DONE exists.

tasks_batch1.txt   Comments 2.3, 3.2, 1.2 and 3.4 (58 tasks)
tasks_optional.txt Comment 1.3: d-only and Vd-only kinetic ablation (12 tasks)
tasks_batch1_with_1.3.txt  both of the above in one list (70 tasks)
tasks_batch2.txt   d-only and Vd-only hydrocarbon test, d-only seeds, thermodynamic and
                   electrostatic single-descriptor ablation (76 tasks)
tasks_d_pc_seeds.txt  d + Pc seeds 1-4, after the stage 1 searches (28 tasks)
tasks_seeds_sets.txt  seeds 1-4 for the other five descriptor sets, plus seed-42 reruns of
                   Electrostatics and OneHot (132 tasks; job_stampede3.slurm)
tasks_al_CO2.txt   active learning, held-out CO2: random, ensemble, evidential (75 tasks)
tasks_al_other.txt active learning, the other five gases: random and ensemble, plus
                   evidential where its uncertainty file is in reference/uncertainty
tasks_pilot.txt    short runs for the dev-queue pilot (11 tasks)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']

# Comment 2.3: the original run plus these extra seeds (5 runs in total).
# For 5 fresh seeds instead, use [0, 1, 2, 3, 4] and drop the original run.
SEEDS = [1, 2, 3, 4]


def batch_size(params):
    return json.load(open(os.path.join(HERE, params)))['params']['batch_size']


def logo(task_id, exp, gas, params, seed=42, extra=''):
    return (task_id, f"--mode logo --experiment {exp} --test-gas {gas} "
                     f"--params {params} --seed {seed}{extra}", params)


def allsix(task_id, seed, extra='', exp='Kinetic'):
    params = 'params/all6_Kinetic.json'
    return (task_id, f"--mode allsix --experiment {exp} --params {params} "
                     f"--seed {seed}{extra}", params)


def write(name, tasks, header):
    # Searches first, then small batch sizes (most optimizer steps), so long tasks start early
    tasks = sorted(tasks, key=lambda t: -1 if t[2] is None else batch_size(t[2]))
    with open(os.path.join(HERE, name), 'w') as f:
        f.write(header)
        for task_id, args, _ in tasks:
            f.write(f"{task_id} {args}\n")
    print(f"{name}: {len(tasks)} tasks")


batch1 = []
# Comment 2.3: seed repeats of the main results (Table 3 and Table 5)
for gas in GASES:
    for s in SEEDS:
        batch1.append(logo(f"seeds_Kinetic_{gas}_s{s}", 'Kinetic', gas,
                           f"params/Kinetic_{gas}.json", s))
for s in SEEDS:
    batch1.append(allsix(f"seeds_allsix_Kinetic_s{s}", s))
# Comment 3.2: corrected N2 critical pressure, saved hyperparameters
for exp in ['Thermodynamic', 'Thermo_and_Kinetic', 'Full']:
    for gas in GASES:
        batch1.append(logo(f"pc_{exp}_{gas}", exp, gas, f"params/{exp}_{gas}.json"))
# Comment 1.2: polymer-only ablation with the kinetic hyperparameters
for gas in GASES:
    batch1.append(logo(f"polyonly_{gas}", 'PolymerOnly', gas, f"params/Kinetic_{gas}.json"))
# Comment 3.4: fingerprint-MLP baseline with its own nested-LOGO search (75 trials)
for gas in GASES:
    batch1.append((f"fpmlp_Kinetic_{gas}",
                   f"--mode fpmlp --experiment Kinetic --test-gas {gas} --n-trials 75 --seed 42",
                   None))
write('tasks_batch1.txt', batch1,
      "# Comments 2.3 (seeds), 3.2 (corrected N2 Pc), 1.2 (polymer-only) "
      "and 3.4 (fingerprint-MLP baseline)\n")

optional = []
# Comment 1.3: are d and Vd redundant? Each one alone, kinetic hyperparameters
for exp in ['Kinetic_d', 'Kinetic_Vd']:
    for gas in GASES:
        optional.append(logo(f"single_{exp}_{gas}", exp, gas, f"params/Kinetic_{gas}.json"))
write('tasks_optional.txt', optional,
      "# Comment 1.3 (optional): single kinetic descriptor ablation\n")
write('tasks_batch1_with_1.3.txt', batch1 + optional,
      "# Batch 1 plus the Comment 1.3 single-descriptor ablation\n")

batch2 = []
# Comments 1.3, 1.4: hydrocarbon test with d only and Vd only (six-gas model, 5 seeds,
# kinetic hyperparameters)
for exp in ['Kinetic_d', 'Kinetic_Vd']:
    for s in [42] + SEEDS:
        batch2.append(allsix(f"seeds_allsix_{exp}_s{s}", s, exp=exp))
# Comments 1.3, 1.4: seed repeats of the d-only held-out-gas runs
# (single_Kinetic_d_<gas> from batch 1 is the seed-42 run)
for gas in GASES:
    for s in SEEDS:
        batch2.append(logo(f"seeds_Kinetic_d_{gas}_s{s}", 'Kinetic_d', gas,
                           f"params/Kinetic_{gas}.json", s))
# Comment 1.3: single-descriptor ablation of the thermodynamic and electrostatic sets,
# with the hyperparameters of the full set
for exp, keys in [('Thermodynamic', ['sigma', 'epsilon', 'omega', 'Tc', 'Pc']),
                  ('Electrostatics', ['q', 'alpha'])]:
    for key in keys:
        for gas in GASES:
            batch2.append(logo(f"single_{exp}_{key}_{gas}", f"{exp}_{key}", gas,
                               f"params/{exp}_{gas}.json"))
write('tasks_batch2.txt', batch2,
      "# Batch 2: d-only and Vd-only hydrocarbon test, d-only seeds, "
      "thermodynamic and electrostatic single-descriptor ablation\n")

# Comment 3.8: active learning scored on a fixed test subset (30% of the held-out gas),
# one acquisition pool for every strategy, nested budgets, 5 paired seeds. The seeds
# match the Kinetic LOGO runs (42 = original, 1-4 = batch 1), which give the N = 0 point.
AL_SEEDS = [42] + SEEDS
AL_BUDGETS = [5, 10, 20, 40, 80]


def al_tasks(gas, strategies):
    params = f"params/Kinetic_{gas}.json"
    return [(f"al_{gas}_{st}_N{n}_s{s}",
             f"--mode al --experiment Kinetic --test-gas {gas} --params {params} "
             f"--strategy {st} --n-active {n} --seed {s}", params)
            for st in strategies for n in AL_BUDGETS for s in AL_SEEDS]


def have_scores(strategy, gas):
    return os.path.exists(os.path.join(HERE, 'reference', 'uncertainty', f'{strategy}_{gas}.csv'))


# d + Pc, stage 2: seeds 1-4 with the hyperparameters found by the stage 1 searches
# (job_hpo.slurm Kinetic_d_Pc <gas> and ... all6, whose final runs are the seed-42 runs).
# The params live in the stage 1 study folders, so the lines name them through $RUN_ROOT.
d_pc = []
for gas in GASES:
    params = f"$RUN_ROOT/retune_Kinetic_d_Pc_{gas}_study/Kinetic_d_Pc_{gas}_best_params.json"
    for s in SEEDS:
        d_pc.append((f"seeds_Kinetic_d_Pc_{gas}_s{s}",
                     f"--mode logo --experiment Kinetic_d_Pc --test-gas {gas} "
                     f"--params {params} --seed {s}", None))
params = "$RUN_ROOT/retune_Kinetic_d_Pc_all6_study/Kinetic_d_Pc_all6_best_params.json"
for s in SEEDS:
    d_pc.append((f"seeds_allsix_Kinetic_d_Pc_s{s}",
                 f"--mode allsix --experiment Kinetic_d_Pc --params {params} --seed {s}", None))
write('tasks_d_pc_seeds.txt', d_pc,
      "# d + Pc, stage 2: seeds 1-4 (submit after the seven Kinetic_d_Pc re-tune jobs)\n")

# Comment 2.3, all descriptor sets: seeds 1-4 for the five sets that had one run, so that every
# bar of Figure 4 is a five-run mean. Thermodynamic, Thermo + Kinetic and Full use the corrected
# N2 Pc; their seed-42 runs are pc_<exp>_<gas> (batch 1) or, for the three cases with a new
# search, its final run, whose hyperparameters are in params/<exp>_<gas>_newsearch.json.
# Electrostatics and OneHot never contained Pc, so their seed-42 values come from the original
# runs; the seed-42 lines below rerun them with this code as a check (they should reproduce
# the original held-out R2).
NEW_SEARCH = {('Thermo_and_Kinetic', 'CH4'), ('Full', 'O2'), ('Full', 'CH4')}
seeds_sets = []
for exp in ['Thermodynamic', 'Thermo_and_Kinetic', 'Full', 'Electrostatics', 'OneHot']:
    for gas in GASES:
        params = (f"params/{exp}_{gas}_newsearch.json" if (exp, gas) in NEW_SEARCH
                  else f"params/{exp}_{gas}.json")
        for s in SEEDS:
            seeds_sets.append(logo(f"seeds_{exp}_{gas}_s{s}", exp, gas, params, s))
        if exp in ('Electrostatics', 'OneHot'):
            seeds_sets.append(logo(f"rerun_{exp}_{gas}_s42", exp, gas, params, 42))
write('tasks_seeds_sets.txt', seeds_sets,
      "# Comment 2.3: seeds 1-4 for Thermodynamic, Thermo + Kinetic, Full, Electrostatics and "
      "OneHot (120 tasks), plus seed-42 reruns of Electrostatics and OneHot (12 tasks)\n")

OTHER = [g for g in GASES if g != 'CO2']
write('tasks_al_CO2.txt', al_tasks('CO2', ['random', 'ensemble', 'evidential']),
      "# Comment 3.8: active learning, held-out CO2\n")
write('tasks_al_other.txt', [t for gas in OTHER for t in al_tasks(gas, ['random', 'ensemble'])],
      "# Comment 3.8: active learning, held-out He, H2, N2, O2 and CH4 (random, ensemble)\n")
# Evidential for the other gases, where the scores are in reference/uncertainty
write('tasks_al_evidential.txt',
      [t for gas in OTHER if have_scores('evidential', gas) for t in al_tasks(gas, ['evidential'])],
      "# Comment 3.8: active learning, evidential, held-out He, H2, N2, O2 and CH4\n")

pilot = [logo('pilot_single_Kinetic_CO2', 'Kinetic', 'CO2', 'params/Kinetic_CO2.json',
              42, ' --epochs 5')]
for i in range(1, 9):
    pilot.append(logo(f"pilot_pack{i}_Kinetic_CO2", 'Kinetic', 'CO2',
                      'params/Kinetic_CO2.json', 100 + i, ' --epochs 5'))
pilot.append(logo('pilot_Full_N2', 'Full', 'N2', 'params/Full_N2.json', 42, ' --epochs 2'))
pilot.append(allsix('pilot_allsix', 42, ' --epochs 2'))
with open(os.path.join(HERE, 'tasks_pilot.txt'), 'w') as f:
    f.write("# Dev-queue pilot: line 1 alone, then lines 2-9 together, then the rest\n")
    for task_id, args, _ in pilot:
        f.write(f"{task_id} {args}\n")
print(f"tasks_pilot.txt: {len(pilot)} tasks")
