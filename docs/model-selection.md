# Agent model selection

This document records how the four agent models in [`models/`](../models/) were chosen: the data, the evaluation protocol, every candidate that was compared, the measured results, and the choice for each agent.

- Reproduce the comparison: `python -m dataset.compare` (about 12 minutes on a laptop CPU). It writes to `runs/compare/h32_d28/`.
- Train the chosen models: `python -m dataset.train` (about 2 minutes). It writes `models/*.joblib` and [`models/model_card.json`](../models/model_card.json).
- Raw results of the run described here: [`model-selection/results.json`](model-selection/results.json) (everything, including cross-validation folds and model parameters), [`model-selection/results.csv`](model-selection/results.csv) (one row per candidate), [`model-selection/tables.md`](model-selection/tables.md) (full tables with all metrics and timing statistics).

**All data come from a household simulator. The numbers compare models on simulated households; they do not indicate accuracy in a real home.**

## 1. Data

| | |
|---|---|
| Source | [`dataset/simulate.py`](../dataset/simulate.py): `simulate(households=32, days=28, seed=7)`. It builds the same WorldSnapshot objects and calls the same feature functions ([`orchestrator/features.py`](../orchestrator/features.py)) as the running service. Labels come only from the simulator's hidden state. One row every 15 simulated minutes |
| Split | By household: households 0–23 for training, 24–31 for testing (3 : 1). No household appears in both |
| Validation | 4-fold `GroupKFold` grouped by household, **inside the 24 training households only** (6 households per fold). The test households are not used for training or for choosing a model; they are used only to report results |
| Fingerprint | SHA-256 of each agent's feature matrix, labels and household ids is stored in `results.json` (`stats.sha256_X_y_groups`), so a rerun can confirm it used identical data |

| Agent | Task | Label | Features | Rows (train / test) |
|---|---|---|---|---|
| Cleaning | Regression | Cleaning need per room, 0–1 (hidden dust level) | 10 | 193,536 / 64,512 |
| Noise | Binary classification | Whether a (device mode, room) pair disturbs the occupant | 10 | 62,484 / 22,173 |
| Temperature | Regression | Thermal sensation of a person at a set temperature (+ too warm / − too cool) | 5 | 265,704 / 97,552 |
| Lighting | Binary classification | Whether a resting person intends to sleep | 7 | 49,198 / 18,976 |

Feature names, missing-value rates and label statistics per agent are listed in [`model-selection/tables.md`](model-selection/tables.md). Positive rate on the test households: noise 0.419, lighting 0.887.

## 2. Candidates

Every candidate uses the same preprocessing, fitted on training rows only: `SimpleImputer(strategy="median", add_indicator=True)` → `StandardScaler()`. Hyperparameters are fixed (no tuning); `random_state=0` wherever a model is random.

**Nine model families** (each in its regression or classification form, depending on the agent):

| Name | Regression | Classification |
|---|---|---|
| `linear` | `LinearRegression()` | `LogisticRegression(C=inf, max_iter=5000)` |
| `linear_l2` | `Ridge(alpha=1.0)` | `LogisticRegression(C=1.0, max_iter=5000)` |
| `linear_elasticnet` | `ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)` | `LogisticRegression(solver="saga", l1_ratio=0.5, C=1.0, max_iter=2000, tol=1e-3)` |
| `poly2_linear` | `PolynomialFeatures(2)` → `StandardScaler` → `Ridge(alpha=1.0)` | `PolynomialFeatures(2)` → `StandardScaler` → `LogisticRegression(C=1.0)` |
| `decision_tree` | `DecisionTreeRegressor(max_depth=12, min_samples_leaf=20)` | `DecisionTreeClassifier(...)`, same settings |
| `random_forest` | `RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=20)` | `RandomForestClassifier(...)`, same settings |
| `extra_trees` | `ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=20)` | `ExtraTreesClassifier(...)`, same settings |
| `hist_gradient_boosting` | `HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05)` | `HistGradientBoostingClassifier(...)`, same settings |
| `mlp` | `MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200)` | `MLPClassifier(...)`, same settings |

**Also measured, for comparison only (not eligible for selection):**

- `rule_baseline`: the hand-written rule each agent falls back to when no model file is present ([`orchestrator/agents.py`](../orchestrator/agents.py)). It is not trained, so it has no cross-validation score.
- `previous_v0.1`: the configurations of the previous model version, without the common preprocessing (`*_deployed` marks the model that version shipped). Cleaning: `HistGradientBoostingRegressor` with monotonic constraints on the first two features (deployed) and constant-imputed `Ridge`. Noise and lighting: constant-imputed `LogisticRegression` (deployed) and `HistGradientBoostingClassifier`. Temperature: constant-imputed `Ridge` (deployed) and `HistGradientBoostingRegressor`.
- `reference_clf_only` (classification agents only): `LinearDiscriminantAnalysis`, `GaussianNB`. They have no regression form, so they are not part of the common nine.

No candidate was dropped because of file size, training time or prediction time; every candidate was trained and measured to the end.

## 3. Measurements

| Measurement | Definition |
|---|---|
| Primary metric | Regression: mean absolute error (MAE). Classification: log loss (it scores the predicted probabilities, which the agents use with thresholds). Lower is better for both |
| Secondary metrics | Regression: RMSE, R². Classification: ROC AUC, accuracy at p ≥ 0.5, Brier score |
| CV score | Mean and standard deviation of the primary metric over the 4 validation folds (all fold values are in `results.json`) |
| Train / test score | Model refitted on all 24 training households, then scored on the training rows and on the 8 test households. Gap = test − train |
| Fit time | Wall-clock seconds to fit on all training rows |
| File size | `joblib.dump(..., compress=3)`, the same format as `models/*.joblib` |
| Prediction time | Single thread. Final estimator only, on already-preprocessed test rows: 300 single-row calls (mean, median, p95) and one 1000-row batch. Full pipeline including preprocessing: 100 single-row calls |

Environment of this run: Python 3.13.1, scikit-learn 1.9.1, numpy 2.5.5, joblib 1.6.0, Intel Core Ultra 7 258V (8 logical CPUs), Windows 11. Timings vary between runs (up to about 2× for tree ensembles); compare them by order of magnitude.

## 4. Selection rule

For each agent, the shipped model is **the candidate among the nine model families with the lowest mean cross-validation score** on the primary metric. The test households play no part in the choice; their scores are reported afterwards. The rule baseline and the previous configurations are shown so the gain can be read directly.

## 5. Results

✅ marks the shipped model. "1-row ms" is the final estimator only (preprocessing excluded). The full tables with RMSE / Brier, median and p95 latency, batch latency and pipeline latency are in [`model-selection/tables.md`](model-selection/tables.md).

### Cleaning (regression, MAE)

| Candidate | Kind | CV MAE (mean ± std) | Train MAE | Test MAE | Gap | Test R² | Fit (s) | File (KB) | 1-row ms |
|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.3232 | 0.3025 | -0.0207 | -2.478 | — | — | — |
| linear | candidate | 0.0678 ± 0.0049 | 0.0662 | 0.0730 | +0.0069 | 0.750 | 0.3 | 1.4 | 0.10 |
| linear_l2 | candidate | 0.0678 ± 0.0049 | 0.0662 | 0.0730 | +0.0069 | 0.750 | 0.2 | 1.3 | 0.06 |
| linear_elasticnet | candidate | 0.0678 ± 0.0049 | 0.0662 | 0.0730 | +0.0068 | 0.750 | 1.0 | 1.4 | 0.15 |
| **poly2_linear** ✅ | candidate | **0.0658 ± 0.0051** | 0.0638 | 0.0709 | +0.0071 | 0.760 | 1.6 | 3.3 | 0.12 |
| decision_tree | candidate | 0.0670 ± 0.0046 | 0.0618 | 0.0723 | +0.0105 | 0.753 | 0.8 | 84.8 | 0.08 |
| random_forest | candidate | 0.0664 ± 0.0047 | 0.0617 | 0.0715 | +0.0098 | 0.758 | 4.2 | 7,569.8 | 4.99 |
| extra_trees | candidate | 0.0660 ± 0.0048 | 0.0624 | 0.0711 | +0.0087 | 0.761 | 3.2 | 7,498.7 | 5.00 |
| hist_gradient_boosting | candidate | 0.0660 ± 0.0048 | 0.0628 | 0.0708 | +0.0081 | 0.763 | 2.3 | 300.7 | 2.84 |
| mlp | candidate | 0.0661 ± 0.0049 | 0.0632 | 0.0715 | +0.0083 | 0.758 | 64.4 | 66.6 | 0.17 |
| v0.1_hgb_deployed | previous_v0.1 | 0.0659 ± 0.0050 | 0.0635 | 0.0706 | +0.0070 | 0.765 | 1.6 | 169.5 | 2.14 |
| v0.1_ridge | previous_v0.1 | 0.0694 ± 0.0048 | 0.0677 | 0.0759 | +0.0082 | 0.730 | 0.1 | 0.8 | 0.17 |

### Noise (classification, log loss)

| Candidate | Kind | CV log loss (mean ± std) | Train log loss | Test log loss | Gap | Test AUC | Test accuracy | Fit (s) | File (KB) | 1-row ms |
|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.6071 | 0.5419 | -0.0652 | 0.784 | 0.753 | — | — | — |
| linear | candidate | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.826 | 0.756 | 0.2 | 1.4 | 0.21 |
| linear_l2 | candidate | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.826 | 0.756 | 0.2 | 1.5 | 0.17 |
| linear_elasticnet | candidate | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.826 | 0.756 | 0.4 | 1.5 | 0.19 |
| poly2_linear | candidate | 0.4892 ± 0.0058 | 0.4820 | 0.4842 | +0.0023 | 0.835 | 0.760 | 0.9 | 3.7 | 0.17 |
| decision_tree | candidate | 0.5589 ± 0.0269 | 0.4536 | 0.5315 | +0.0779 | 0.824 | 0.749 | 0.2 | 44.7 | 0.16 |
| random_forest | candidate | 0.4941 ± 0.0118 | 0.4574 | 0.4894 | +0.0320 | 0.833 | 0.761 | 0.9 | 3,746.8 | 9.28 |
| extra_trees | candidate | 0.4874 ± 0.0072 | 0.4667 | 0.4862 | +0.0195 | 0.836 | 0.766 | 0.8 | 4,126.1 | 9.80 |
| hist_gradient_boosting | candidate | 0.5021 ± 0.0113 | 0.4618 | 0.4937 | +0.0319 | 0.827 | 0.765 | 1.2 | 247.7 | 2.87 |
| **mlp** ✅ | candidate | **0.4854 ± 0.0070** | 0.4746 | 0.4833 | +0.0087 | 0.836 | 0.768 | 11.9 | 73.5 | 0.18 |
| v0.1_logreg_deployed | previous_v0.1 | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.826 | 0.755 | 0.1 | 1.0 | 0.16 |
| v0.1_hgb | previous_v0.1 | 0.5027 ± 0.0107 | 0.4631 | 0.4925 | +0.0294 | 0.828 | 0.758 | 1.1 | 199.1 | 2.64 |
| ref_lda | reference_clf_only | 0.5047 ± 0.0031 | 0.4997 | 0.4856 | -0.0142 | 0.826 | 0.754 | 0.1 | 1.8 | 0.20 |
| ref_gaussian_nb | reference_clf_only | 0.8808 ± 0.0433 | 0.8679 | 0.8106 | -0.0573 | 0.796 | 0.755 | 0.1 | 1.6 | 0.33 |

### Temperature (regression, MAE)

| Candidate | Kind | CV MAE (mean ± std) | Train MAE | Test MAE | Gap | Test R² | Fit (s) | File (KB) | 1-row ms |
|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.6986 | 0.7003 | +0.0017 | 0.893 | — | — | — |
| linear | candidate | 0.3682 ± 0.0591 | 0.3583 | 0.3969 | +0.0386 | 0.966 | 0.3 | 1.1 | 0.14 |
| linear_l2 | candidate | 0.3682 ± 0.0591 | 0.3583 | 0.3969 | +0.0386 | 0.966 | 0.2 | 1.1 | 0.14 |
| **linear_elasticnet** ✅ | candidate | **0.3681 ± 0.0590** | 0.3583 | 0.3968 | +0.0385 | 0.966 | 0.2 | 1.2 | 0.14 |
| poly2_linear | candidate | 0.3686 ± 0.0590 | 0.3583 | 0.3970 | +0.0387 | 0.966 | 0.6 | 1.7 | 0.13 |
| decision_tree | candidate | 0.3734 ± 0.0547 | 0.3476 | 0.4162 | +0.0686 | 0.963 | 0.6 | 90.7 | 0.16 |
| random_forest | candidate | 0.3726 ± 0.0549 | 0.3474 | 0.4156 | +0.0682 | 0.963 | 3.9 | 8,078.2 | 10.38 |
| extra_trees | candidate | 0.3702 ± 0.0552 | 0.3497 | 0.4121 | +0.0624 | 0.964 | 3.8 | 3,233.8 | 10.33 |
| hist_gradient_boosting | candidate | 0.3715 ± 0.0568 | 0.3498 | 0.4124 | +0.0626 | 0.964 | 2.7 | 290.0 | 3.53 |
| mlp | candidate | 0.3733 ± 0.0621 | 0.3583 | 0.3972 | +0.0389 | 0.966 | 19.3 | 64.2 | 0.13 |
| v0.1_ridge_deployed | previous_v0.1 | 0.3682 ± 0.0591 | 0.3583 | 0.3969 | +0.0386 | 0.966 | 0.0 | 0.8 | 0.17 |
| v0.1_hgb | previous_v0.1 | 0.3715 ± 0.0569 | 0.3498 | 0.4122 | +0.0625 | 0.964 | 3.5 | 286.4 | 5.09 |

### Lighting (classification, log loss)

| Candidate | Kind | CV log loss (mean ± std) | Train log loss | Test log loss | Gap | Test AUC | Test accuracy | Fit (s) | File (KB) | 1-row ms |
|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.5129 | 0.5200 | +0.0071 | 0.656 | 0.578 | — | — | — |
| linear | candidate | 0.2367 ± 0.0087 | 0.2365 | 0.2580 | +0.0215 | 0.822 | 0.906 | 0.1 | 1.3 | 0.25 |
| linear_l2 | candidate | 0.2367 ± 0.0087 | 0.2365 | 0.2580 | +0.0215 | 0.822 | 0.906 | 0.1 | 1.3 | 0.32 |
| linear_elasticnet | candidate | 0.2367 ± 0.0087 | 0.2365 | 0.2580 | +0.0215 | 0.822 | 0.906 | 0.4 | 1.3 | 0.26 |
| poly2_linear | candidate | 0.2299 ± 0.0085 | 0.2295 | 0.2503 | +0.0208 | 0.836 | 0.908 | 0.3 | 2.6 | 0.17 |
| decision_tree | candidate | 0.2503 ± 0.0161 | 0.2202 | 0.2675 | +0.0473 | 0.829 | 0.907 | 0.1 | 22.8 | 0.15 |
| random_forest | candidate | 0.2310 ± 0.0094 | 0.2214 | 0.2526 | +0.0312 | 0.833 | 0.907 | 0.6 | 1,965.8 | 9.58 |
| extra_trees | candidate | 0.2301 ± 0.0087 | 0.2229 | 0.2510 | +0.0281 | 0.834 | 0.908 | 0.5 | 2,090.1 | 9.35 |
| **hist_gradient_boosting** ✅ | candidate | **0.2289 ± 0.0091** | 0.2234 | 0.2493 | +0.0259 | 0.838 | 0.908 | 0.7 | 113.9 | 1.34 |
| mlp | candidate | 0.2317 ± 0.0076 | 0.2311 | 0.2547 | +0.0236 | 0.831 | 0.908 | 3.2 | 67.3 | 0.20 |
| v0.1_logreg_deployed | previous_v0.1 | 0.2370 ± 0.0086 | 0.2367 | 0.2581 | +0.0214 | 0.821 | 0.906 | 0.1 | 0.9 | 0.28 |
| v0.1_hgb | previous_v0.1 | 0.2289 ± 0.0092 | 0.2235 | 0.2491 | +0.0256 | 0.838 | 0.908 | 0.5 | 108.5 | 1.52 |
| ref_lda | reference_clf_only | 0.2615 ± 0.0143 | 0.2611 | 0.2921 | +0.0310 | 0.819 | 0.906 | 0.1 | 1.6 | 0.29 |
| ref_gaussian_nb | reference_clf_only | 0.9474 ± 0.0451 | 0.9473 | 1.0741 | +0.1268 | 0.767 | 0.908 | 0.1 | 1.4 | 0.34 |

## 6. Choice per agent

| Agent | Shipped model | CV | Test | Rule baseline (test) | Previous shipped model (test) |
|---|---|---|---|---|---|
| Cleaning | `poly2_linear` | MAE 0.0658 ± 0.0051 | MAE 0.0709 | MAE 0.3025 | HistGradientBoosting, MAE 0.0706 |
| Noise | `mlp` | log loss 0.4854 ± 0.0070 | log loss 0.4833 | log loss 0.5419 | LogisticRegression, log loss 0.4928 |
| Temperature | `linear_elasticnet` | MAE 0.3681 ± 0.0590 | MAE 0.3968 | MAE 0.7003 | Ridge, MAE 0.3969 |
| Lighting | `hist_gradient_boosting` | log loss 0.2289 ± 0.0091 | log loss 0.2493 | log loss 0.5200 | LogisticRegression, log loss 0.2581 |

**Cleaning — `poly2_linear`.** Lowest CV MAE (0.0658). Extra trees, histogram gradient boosting and the MLP follow within 0.0003, well inside one fold standard deviation (≈ 0.005), so the models are close; the polynomial model is also one of the smallest (3.3 KB) and fastest. Plain linear models are clearly worse (0.0678), which shows that interactions between the features matter. Every model reduces the rule's test MAE by about 4×.

**Noise — `mlp`.** Lowest CV log loss (0.4854), followed by extra trees (0.4874) and `poly2_linear` (0.4892). Its train–test gap is small (+0.009), while the single decision tree overfits strongly (gap +0.078) and histogram gradient boosting does worse than the linear models in CV. Compared with the previous logistic regression, test log loss improves from 0.4928 to 0.4833 and AUC from 0.826 to 0.836. The noise agent proposes low-noise mode at p ≥ 0.5.

**Temperature — `linear_elasticnet`.** All four linear-family models are tied (CV MAE 0.3681–0.3686, test 0.3968–0.3970, R² 0.966); ElasticNet has the lowest CV mean by a margin far below the fold standard deviation (0.059), and it is chosen by the same rule as the other agents. The tree-based models fit the training rows better but generalize worse (train–test gap ≈ +0.06 vs +0.039 for the linear models), which is consistent with a label that is close to linear in the features. The temperature agent picks the set temperature that minimizes the sum of squared predicted sensations, and a linear model keeps that search smooth.

**Lighting — `hist_gradient_boosting`.** Lowest CV log loss (0.2289), with `poly2_linear` (0.2299) and extra trees (0.2301) close behind. Accuracy is not informative here: 88.7 % of test rows are positive, and every model's accuracy is 0.906–0.908; log loss and AUC (0.838, the highest) separate the models. The lighting agent asks the sleep question at p ≥ 0.3, so calibrated probabilities matter. The previous configuration's gradient-boosting variant (`v0.1_hgb`) scores the same; the shipped model adds the common preprocessing so that all four agents share one pipeline format.

## 7. Shipped models

[`dataset/train.py`](../dataset/train.py) fits exactly these four configurations on the 24 training households and saves them as `models/<agent>.joblib` (keys `model`, `kind`, `version`, `features`; version `0.2`). Their predictions are identical to the corresponding candidates above. [`models/model_card.json`](../models/model_card.json) records, for each shipped model, its CV folds, train and test metrics, the rule baseline's test metrics, fit time, file size and single-row prediction time.

At run time ([`orchestrator/agents.py`](../orchestrator/agents.py)) a model is used only if its saved feature list matches the agent's current feature order; otherwise the agent falls back to its rule. With the new models the demo scenario (t0–t7) produces the same device commands, speech and questions as before; only the agents' scores and model names in the decision records change.

## 8. Limitations

- The data are simulated. The ranking may differ on real homes, and the absolute numbers say nothing about real-world accuracy.
- Hyperparameters were fixed, not tuned, for every family; a tuned model of another family could rank differently.
- Many differences between the top candidates are smaller than one fold standard deviation. The rule (lowest CV mean) is deterministic, but those candidates should be read as roughly equivalent.
- Prediction times depend on the machine and vary between runs.
