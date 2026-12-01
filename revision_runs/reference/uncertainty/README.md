# Uncertainty scores for active learning

One row per held-out-gas sample, in the same order as `original_Kinetic_test_<gas>_predictions.csv`.

- `ensemble_<gas>.csv`: `uncertainty` is the SD over the 20 ensemble members (`y_std`), from
  `Figures/SI_figures/active_learning/ensemble/<gas>/Kinetic_ensemble_test_<gas>_predictions.csv`.
- `evidential_<gas>.csv`: `uncertainty` is the epistemic SD of the calibrated evidential model,
  from `leave_one_gas_out/logo_with_optuna_round_five/evidential/<gas>/Kinetic_evidential_test_<gas>_predictions.csv`
  on Lonestar6 (the CO2 file is identical to `active_learning/evidential/CO2/` in the repository).

Both models were trained on the five other gases only, so the scores do not depend on the
active-learning split.
