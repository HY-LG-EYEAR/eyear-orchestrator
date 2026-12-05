# Candidate comparison — 32 households × 28 days (seed 7)

- Run: 2026-12-05T08:33:04+00:00 → 2026-12-05T08:44:33+00:00 UTC (11.5 min; simulation 42.4 s)
- Split: household-level: households 0..23 train, 24..31 test. Validation: GroupKFold(4) over training households only; test households are used for reporting only.
- Environment: Python 3.13.1, scikit-learn 1.9.1, numpy 2.5.5, joblib 1.6.0, Intel(R) Core(TM) Ultra 7 258V (8 logical CPUs), Windows-11-10.0.26200-SP0
- Latency is single-threaded. '1-row ms' = final estimator only (preprocessing excluded); 'pipeline 1-row ms' = including preprocessing. Timings vary run to run; compare orders of magnitude.
- ✅ = model shipped in `models/` (see `docs/model-selection.md`).

## cleaning (regression)

- Rows: 258,048 total / 193,536 train / 64,512 test; 10 features: hours_since_clean, occupied_hours_since_clean, hours_to_deadline, is_due, is_bedroom, is_living, is_kitchen, occupied_now, hour_sin, hour_cos
- Missing values: hours_since_clean 1.6%, hours_to_deadline 92.5%
- Label: train_mean 0.2487, test_mean 0.2729, train_std 0.1783, test_std 0.1948
- Data fingerprint (SHA-256): `ee8ac6e8f8aac142…`
- Primary metric: **mae** (lower is better). Secondary: rmse, r2

| Candidate | Kind | CV mae mean ± std | Train mae | Test mae | Gap (test − train) | Train / test rmse | Train / test r2 | Fit (s) | File (MB) | 1-row ms mean | 1-row ms median | 1-row ms p95 | Batch µs/row | Pipeline 1-row ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.3232 | 0.3025 | -0.0207 | 0.3837 / 0.3633 | -3.6320 / -2.4779 | 0.00 | 0.000 | 0.001 |  |  | 1.02 |  |
| linear | candidate | 0.0678 ± 0.0049 | 0.0662 | 0.0730 | 0.0069 | 0.0872 / 0.0974 | 0.7607 / 0.7502 | 0.28 | 0.001 | 0.101 | 0.061 | 0.158 | 0.22 | 1.80 |
| linear_l2 | candidate | 0.0678 ± 0.0049 | 0.0662 | 0.0730 | 0.0069 | 0.0872 / 0.0974 | 0.7607 / 0.7502 | 0.23 | 0.001 | 0.062 | 0.057 | 0.068 | 0.19 | 1.66 |
| linear_elasticnet | candidate | 0.0678 ± 0.0049 | 0.0662 | 0.0730 | 0.0068 | 0.0872 / 0.0973 | 0.7607 / 0.7503 | 1.04 | 0.001 | 0.151 | 0.127 | 0.272 | 0.29 | 3.15 |
| poly2_linear ✅ | candidate | 0.0658 ± 0.0051 | 0.0638 | 0.0709 | 0.0071 | 0.0839 / 0.0954 | 0.7784 / 0.7604 | 1.58 | 0.003 | 0.122 | 0.107 | 0.159 | 0.63 | 3.64 |
| decision_tree | candidate | 0.0670 ± 0.0046 | 0.0618 | 0.0723 | 0.0105 | 0.0815 / 0.0968 | 0.7912 / 0.7530 | 0.79 | 0.085 | 0.085 | 0.067 | 0.155 | 0.73 | 3.68 |
| random_forest | candidate | 0.0664 ± 0.0047 | 0.0617 | 0.0715 | 0.0098 | 0.0811 / 0.0958 | 0.7932 / 0.7585 | 4.16 | 7.570 | 4.989 | 4.522 | 6.792 | 21.55 | 6.54 |
| extra_trees | candidate | 0.0660 ± 0.0048 | 0.0624 | 0.0711 | 0.0087 | 0.0820 / 0.0952 | 0.7885 / 0.7614 | 3.21 | 7.499 | 4.995 | 4.548 | 7.189 | 20.50 | 6.75 |
| hist_gradient_boosting | candidate | 0.0660 ± 0.0048 | 0.0628 | 0.0708 | 0.0081 | 0.0824 / 0.0949 | 0.7866 / 0.7627 | 2.28 | 0.301 | 2.843 | 2.664 | 5.262 | 4.42 | 4.77 |
| mlp | candidate | 0.0661 ± 0.0049 | 0.0632 | 0.0715 | 0.0083 | 0.0830 / 0.0957 | 0.7830 / 0.7585 | 64.40 | 0.067 | 0.168 | 0.145 | 0.311 | 1.98 | 3.35 |
| v0.1_hgb_deployed | previous_v0.1 | 0.0659 ± 0.0050 | 0.0635 | 0.0706 | 0.0070 | 0.0836 / 0.0944 | 0.7800 / 0.7651 | 1.61 | 0.169 | 2.139 | 1.854 | 4.256 | 3.84 | 2.08 |
| v0.1_ridge | previous_v0.1 | 0.0694 ± 0.0048 | 0.0677 | 0.0759 | 0.0082 | 0.0894 / 0.1013 | 0.7484 / 0.7296 | 0.06 | 0.001 | 0.166 | 0.127 | 0.315 | 0.35 | 3.16 |

Orderings (for reference):
- By CV score: poly2_linear (0.0658) < v0.1_hgb_deployed (0.0659) < extra_trees (0.0660) < hist_gradient_boosting (0.0660) < mlp (0.0661) < random_forest (0.0664) < decision_tree (0.0670) < linear_elasticnet (0.0678) < linear (0.0678) < linear_l2 (0.0678) < v0.1_ridge (0.0694)
- By test score: v0.1_hgb_deployed (0.0706) < hist_gradient_boosting (0.0708) < poly2_linear (0.0709) < extra_trees (0.0711) < random_forest (0.0715) < mlp (0.0715) < decision_tree (0.0723) < linear_elasticnet (0.0730) < linear (0.0730) < linear_l2 (0.0730) < v0.1_ridge (0.0759)
- By file size: v0.1_ridge (0.001 MB) < linear_l2 (0.001 MB) < linear_elasticnet (0.001 MB) < linear (0.001 MB) < poly2_linear (0.003 MB) < mlp (0.067 MB) < decision_tree (0.085 MB) < v0.1_hgb_deployed (0.169 MB) < hist_gradient_boosting (0.301 MB) < extra_trees (7.499 MB) < random_forest (7.570 MB)

## noise (classification)

- Rows: 84,657 total / 62,484 train / 22,173 test; 10 features: level, influence, influence_missing, same_room, resting, confirmed, quiet_pref, quiet_pref_missing, hour_sin, hour_cos
- Missing values: influence 37.2%, quiet_pref 53.5%
- Label: train_std 0.4999, test_std 0.4934, positive_rate_train 0.4884, positive_rate_test 0.4190
- Data fingerprint (SHA-256): `8c3ccb2b2db66fc0…`
- Primary metric: **log_loss** (lower is better). Secondary: auc, accuracy, brier (accuracy at p ≥ 0.5)

| Candidate | Kind | CV log_loss mean ± std | Train log_loss | Test log_loss | Gap (test − train) | Train / test auc | Train / test accuracy | Train / test brier | Fit (s) | File (MB) | 1-row ms mean | 1-row ms median | 1-row ms p95 | Batch µs/row | Pipeline 1-row ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.6071 | 0.5419 | -0.0652 | 0.7699 / 0.7841 | 0.7363 / 0.7528 | 0.1979 / 0.1750 | 0.00 | 0.000 | 0.001 |  |  | 0.86 |  |
| linear | candidate | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.8281 / 0.8261 | 0.7519 / 0.7558 | 0.1657 / 0.1630 | 0.15 | 0.001 | 0.213 | 0.144 | 0.364 | 0.38 | 4.33 |
| linear_l2 | candidate | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.8281 / 0.8261 | 0.7519 / 0.7557 | 0.1657 / 0.1630 | 0.15 | 0.001 | 0.170 | 0.144 | 0.309 | 0.42 | 3.54 |
| linear_elasticnet | candidate | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.8281 / 0.8261 | 0.7519 / 0.7556 | 0.1657 / 0.1629 | 0.39 | 0.001 | 0.186 | 0.159 | 0.354 | 0.48 | 4.17 |
| poly2_linear | candidate | 0.4892 ± 0.0058 | 0.4820 | 0.4842 | 0.0023 | 0.8390 / 0.8352 | 0.7542 / 0.7602 | 0.1601 / 0.1592 | 0.89 | 0.004 | 0.170 | 0.143 | 0.254 | 0.58 | 4.16 |
| decision_tree | candidate | 0.5589 ± 0.0269 | 0.4536 | 0.5315 | 0.0779 | 0.8594 / 0.8239 | 0.7733 / 0.7492 | 0.1504 / 0.1656 | 0.21 | 0.045 | 0.162 | 0.135 | 0.182 | 0.62 | 3.39 |
| random_forest | candidate | 0.4941 ± 0.0118 | 0.4574 | 0.4894 | 0.0320 | 0.8588 / 0.8331 | 0.7750 / 0.7615 | 0.1511 / 0.1600 | 0.90 | 3.747 | 9.278 | 9.308 | 11.189 | 32.46 | 12.76 |
| extra_trees | candidate | 0.4874 ± 0.0072 | 0.4667 | 0.4862 | 0.0195 | 0.8523 / 0.8356 | 0.7704 / 0.7663 | 0.1546 / 0.1591 | 0.79 | 4.126 | 9.795 | 9.744 | 11.898 | 30.51 | 13.21 |
| hist_gradient_boosting | candidate | 0.5021 ± 0.0113 | 0.4618 | 0.4937 | 0.0319 | 0.8557 / 0.8270 | 0.7705 / 0.7646 | 0.1524 / 0.1627 | 1.21 | 0.248 | 2.866 | 2.592 | 5.232 | 5.93 | 5.81 |
| mlp ✅ | candidate | 0.4854 ± 0.0070 | 0.4746 | 0.4833 | 0.0087 | 0.8450 / 0.8361 | 0.7646 / 0.7681 | 0.1572 / 0.1588 | 11.92 | 0.074 | 0.179 | 0.148 | 0.362 | 1.29 | 3.65 |
| v0.1_logreg_deployed | previous_v0.1 | 0.4992 ± 0.0036 | 0.4950 | 0.4928 | -0.0022 | 0.8281 / 0.8262 | 0.7517 / 0.7554 | 0.1657 / 0.1629 | 0.13 | 0.001 | 0.163 | 0.146 | 0.309 | 0.36 | 3.03 |
| v0.1_hgb | previous_v0.1 | 0.5027 ± 0.0107 | 0.4631 | 0.4925 | 0.0294 | 0.8545 / 0.8281 | 0.7702 / 0.7579 | 0.1529 / 0.1625 | 1.09 | 0.199 | 2.644 | 2.144 | 5.115 | 4.18 | 2.60 |
| ref_lda | reference_clf_only | 0.5047 ± 0.0031 | 0.4997 | 0.4856 | -0.0142 | 0.8274 / 0.8256 | 0.7491 / 0.7540 | 0.1670 / 0.1605 | 0.15 | 0.002 | 0.201 | 0.159 | 0.440 | 0.33 | 3.50 |
| ref_gaussian_nb | reference_clf_only | 0.8808 ± 0.0433 | 0.8679 | 0.8106 | -0.0573 | 0.7992 / 0.7957 | 0.7185 / 0.7554 | 0.2169 / 0.1896 | 0.11 | 0.002 | 0.330 | 0.264 | 0.732 | 0.83 | 3.91 |

Orderings (for reference):
- By CV score: mlp (0.4854) < extra_trees (0.4874) < poly2_linear (0.4892) < random_forest (0.4941) < v0.1_logreg_deployed (0.4992) < linear_l2 (0.4992) < linear (0.4992) < linear_elasticnet (0.4992) < hist_gradient_boosting (0.5021) < v0.1_hgb (0.5027) < ref_lda (0.5047) < decision_tree (0.5589) < ref_gaussian_nb (0.8808)
- By test score: mlp (0.4833) < poly2_linear (0.4842) < ref_lda (0.4856) < extra_trees (0.4862) < random_forest (0.4894) < v0.1_hgb (0.4925) < v0.1_logreg_deployed (0.4928) < linear_elasticnet (0.4928) < linear_l2 (0.4928) < linear (0.4928) < hist_gradient_boosting (0.4937) < decision_tree (0.5315) < ref_gaussian_nb (0.8106)
- By file size: v0.1_logreg_deployed (0.001 MB) < linear (0.001 MB) < linear_l2 (0.001 MB) < linear_elasticnet (0.001 MB) < ref_gaussian_nb (0.002 MB) < ref_lda (0.002 MB) < poly2_linear (0.004 MB) < decision_tree (0.045 MB) < mlp (0.074 MB) < v0.1_hgb (0.199 MB) < hist_gradient_boosting (0.248 MB) < random_forest (3.747 MB) < extra_trees (4.126 MB)

## temperature (regression)

- Rows: 363,256 total / 265,704 train / 97,552 test; 5 features: delta, room_delta, room_temp_missing, resting, pref_width
- Missing values: room_delta 39.9%
- Label: train_mean -0.7047, test_mean -0.6416, train_std 2.7034, test_std 2.6280
- Data fingerprint (SHA-256): `21dd491ec1dc33f1…`
- Primary metric: **mae** (lower is better). Secondary: rmse, r2

| Candidate | Kind | CV mae mean ± std | Train mae | Test mae | Gap (test − train) | Train / test rmse | Train / test r2 | Fit (s) | File (MB) | 1-row ms mean | 1-row ms median | 1-row ms p95 | Batch µs/row | Pipeline 1-row ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.6986 | 0.7003 | 0.0017 | 0.8577 / 0.8601 | 0.8993 / 0.8929 | 0.00 | 0.000 | 0.000 |  |  | 0.42 |  |
| linear | candidate | 0.3682 ± 0.0591 | 0.3583 | 0.3969 | 0.0386 | 0.4545 / 0.4868 | 0.9717 / 0.9657 | 0.26 | 0.001 | 0.144 | 0.116 | 0.139 | 0.38 | 4.02 |
| linear_l2 | candidate | 0.3682 ± 0.0591 | 0.3583 | 0.3969 | 0.0386 | 0.4545 / 0.4868 | 0.9717 / 0.9657 | 0.22 | 0.001 | 0.138 | 0.119 | 0.265 | 0.35 | 3.57 |
| linear_elasticnet ✅ | candidate | 0.3681 ± 0.0590 | 0.3583 | 0.3968 | 0.0385 | 0.4545 / 0.4866 | 0.9717 / 0.9657 | 0.22 | 0.001 | 0.141 | 0.123 | 0.250 | 0.28 | 3.29 |
| poly2_linear | candidate | 0.3686 ± 0.0590 | 0.3583 | 0.3970 | 0.0387 | 0.4544 / 0.4868 | 0.9717 / 0.9657 | 0.64 | 0.002 | 0.127 | 0.117 | 0.201 | 0.32 | 3.63 |
| decision_tree | candidate | 0.3734 ± 0.0547 | 0.3476 | 0.4162 | 0.0686 | 0.4429 / 0.5073 | 0.9732 / 0.9627 | 0.63 | 0.091 | 0.162 | 0.132 | 0.322 | 0.54 | 3.53 |
| random_forest | candidate | 0.3726 ± 0.0549 | 0.3474 | 0.4156 | 0.0682 | 0.4426 / 0.5063 | 0.9732 / 0.9629 | 3.94 | 8.078 | 10.377 | 10.283 | 12.991 | 41.17 | 14.92 |
| extra_trees | candidate | 0.3702 ± 0.0552 | 0.3497 | 0.4121 | 0.0624 | 0.4452 / 0.5020 | 0.9729 / 0.9635 | 3.78 | 3.234 | 10.326 | 10.221 | 12.504 | 29.82 | 13.63 |
| hist_gradient_boosting | candidate | 0.3715 ± 0.0568 | 0.3498 | 0.4124 | 0.0626 | 0.4453 / 0.5020 | 0.9729 / 0.9635 | 2.72 | 0.290 | 3.530 | 3.286 | 6.123 | 5.57 | 6.47 |
| mlp | candidate | 0.3733 ± 0.0621 | 0.3583 | 0.3972 | 0.0389 | 0.4544 / 0.4871 | 0.9717 / 0.9656 | 19.28 | 0.064 | 0.129 | 0.107 | 0.246 | 1.35 | 3.21 |
| v0.1_ridge_deployed | previous_v0.1 | 0.3682 ± 0.0591 | 0.3583 | 0.3969 | 0.0386 | 0.4545 / 0.4868 | 0.9717 / 0.9657 | 0.05 | 0.001 | 0.168 | 0.130 | 0.395 | 0.32 | 3.25 |
| v0.1_hgb | previous_v0.1 | 0.3715 ± 0.0569 | 0.3498 | 0.4122 | 0.0625 | 0.4452 / 0.5019 | 0.9729 / 0.9635 | 3.48 | 0.286 | 5.093 | 4.213 | 8.866 | 5.67 | 4.30 |

Orderings (for reference):
- By CV score: linear_elasticnet (0.3681) < linear_l2 (0.3682) < v0.1_ridge_deployed (0.3682) < linear (0.3682) < poly2_linear (0.3686) < extra_trees (0.3702) < v0.1_hgb (0.3715) < hist_gradient_boosting (0.3715) < random_forest (0.3726) < mlp (0.3733) < decision_tree (0.3734)
- By test score: linear_elasticnet (0.3968) < linear_l2 (0.3969) < v0.1_ridge_deployed (0.3969) < linear (0.3969) < poly2_linear (0.3970) < mlp (0.3972) < extra_trees (0.4121) < v0.1_hgb (0.4122) < hist_gradient_boosting (0.4124) < random_forest (0.4156) < decision_tree (0.4162)
- By file size: v0.1_ridge_deployed (0.001 MB) < linear_l2 (0.001 MB) < linear (0.001 MB) < linear_elasticnet (0.001 MB) < poly2_linear (0.002 MB) < mlp (0.064 MB) < decision_tree (0.091 MB) < v0.1_hgb (0.286 MB) < hist_gradient_boosting (0.290 MB) < extra_trees (3.234 MB) < random_forest (8.078 MB)

## lighting (classification)

- Rows: 68,174 total / 49,198 train / 18,976 test; 7 features: hour_sin, hour_cos, is_bedroom, log_rest_min, bright, lying, confirmed
- Missing values: log_rest_min 19.7%
- Label: train_std 0.3022, test_std 0.3164, positive_rate_train 0.8984, positive_rate_test 0.8872
- Data fingerprint (SHA-256): `58080d5331bf96b9…`
- Primary metric: **log_loss** (lower is better). Secondary: auc, accuracy, brier (accuracy at p ≥ 0.5)

| Candidate | Kind | CV log_loss mean ± std | Train log_loss | Test log_loss | Gap (test − train) | Train / test auc | Train / test accuracy | Train / test brier | Fit (s) | File (MB) | 1-row ms mean | 1-row ms median | 1-row ms p95 | Batch µs/row | Pipeline 1-row ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | — | 0.5129 | 0.5200 | 0.0071 | 0.6623 / 0.6565 | 0.5765 / 0.5782 | 0.1805 / 0.1828 | 0.00 | 0.000 | 0.001 |  |  | 0.82 |  |
| linear | candidate | 0.2367 ± 0.0087 | 0.2365 | 0.2580 | 0.0215 | 0.8259 / 0.8215 | 0.9169 / 0.9065 | 0.0656 / 0.0729 | 0.11 | 0.001 | 0.250 | 0.174 | 0.656 | 0.31 | 3.28 |
| linear_l2 | candidate | 0.2367 ± 0.0087 | 0.2365 | 0.2580 | 0.0215 | 0.8259 / 0.8215 | 0.9169 / 0.9065 | 0.0656 / 0.0729 | 0.10 | 0.001 | 0.322 | 0.172 | 1.043 | 0.48 | 3.67 |
| linear_elasticnet | candidate | 0.2367 ± 0.0087 | 0.2365 | 0.2580 | 0.0215 | 0.8259 / 0.8215 | 0.9169 / 0.9065 | 0.0656 / 0.0729 | 0.40 | 0.001 | 0.263 | 0.144 | 0.371 | 0.31 | 3.41 |
| poly2_linear | candidate | 0.2299 ± 0.0085 | 0.2295 | 0.2503 | 0.0208 | 0.8402 / 0.8358 | 0.9182 / 0.9079 | 0.0640 / 0.0709 | 0.32 | 0.003 | 0.172 | 0.148 | 0.278 | 0.48 | 4.08 |
| decision_tree | candidate | 0.2503 ± 0.0161 | 0.2202 | 0.2675 | 0.0473 | 0.8604 / 0.8285 | 0.9185 / 0.9070 | 0.0625 / 0.0712 | 0.13 | 0.023 | 0.146 | 0.124 | 0.267 | 0.51 | 3.40 |
| random_forest | candidate | 0.2310 ± 0.0094 | 0.2214 | 0.2526 | 0.0312 | 0.8621 / 0.8329 | 0.9185 / 0.9069 | 0.0626 / 0.0711 | 0.64 | 1.966 | 9.583 | 9.406 | 11.638 | 26.94 | 13.27 |
| extra_trees | candidate | 0.2301 ± 0.0087 | 0.2229 | 0.2510 | 0.0281 | 0.8588 / 0.8343 | 0.9184 / 0.9075 | 0.0627 / 0.0710 | 0.55 | 2.090 | 9.349 | 9.368 | 10.979 | 26.16 | 13.06 |
| hist_gradient_boosting ✅ | candidate | 0.2289 ± 0.0091 | 0.2234 | 0.2493 | 0.0259 | 0.8568 / 0.8376 | 0.9182 / 0.9079 | 0.0629 / 0.0705 | 0.65 | 0.114 | 1.342 | 1.213 | 2.339 | 2.66 | 4.79 |
| mlp | candidate | 0.2317 ± 0.0076 | 0.2311 | 0.2547 | 0.0236 | 0.8385 / 0.8308 | 0.9182 / 0.9079 | 0.0643 / 0.0717 | 3.23 | 0.067 | 0.198 | 0.154 | 0.463 | 2.51 | 3.34 |
| v0.1_logreg_deployed | previous_v0.1 | 0.2370 ± 0.0086 | 0.2367 | 0.2581 | 0.0214 | 0.8259 / 0.8214 | 0.9169 / 0.9065 | 0.0656 / 0.0729 | 0.13 | 0.001 | 0.278 | 0.198 | 0.741 | 0.27 | 3.38 |
| v0.1_hgb | previous_v0.1 | 0.2289 ± 0.0092 | 0.2235 | 0.2491 | 0.0256 | 0.8565 / 0.8381 | 0.9182 / 0.9079 | 0.0629 / 0.0705 | 0.54 | 0.108 | 1.520 | 1.146 | 3.544 | 4.74 | 2.07 |
| ref_lda | reference_clf_only | 0.2615 ± 0.0143 | 0.2611 | 0.2921 | 0.0310 | 0.8249 / 0.8189 | 0.9169 / 0.9065 | 0.0679 / 0.0762 | 0.09 | 0.002 | 0.290 | 0.183 | 0.746 | 0.30 | 3.46 |
| ref_gaussian_nb | reference_clf_only | 0.9474 ± 0.0451 | 0.9473 | 1.0741 | 0.1268 | 0.7793 / 0.7667 | 0.9182 / 0.9079 | 0.0818 / 0.0921 | 0.06 | 0.001 | 0.337 | 0.265 | 0.685 | 0.81 | 3.59 |

Orderings (for reference):
- By CV score: hist_gradient_boosting (0.2289) < v0.1_hgb (0.2289) < poly2_linear (0.2299) < extra_trees (0.2301) < random_forest (0.2310) < mlp (0.2317) < linear (0.2367) < linear_elasticnet (0.2367) < linear_l2 (0.2367) < v0.1_logreg_deployed (0.2370) < decision_tree (0.2503) < ref_lda (0.2615) < ref_gaussian_nb (0.9474)
- By test score: v0.1_hgb (0.2491) < hist_gradient_boosting (0.2493) < poly2_linear (0.2503) < extra_trees (0.2510) < random_forest (0.2526) < mlp (0.2547) < linear (0.2580) < linear_elasticnet (0.2580) < linear_l2 (0.2580) < v0.1_logreg_deployed (0.2581) < decision_tree (0.2675) < ref_lda (0.2921) < ref_gaussian_nb (1.0741)
- By file size: v0.1_logreg_deployed (0.001 MB) < linear (0.001 MB) < linear_l2 (0.001 MB) < linear_elasticnet (0.001 MB) < ref_gaussian_nb (0.001 MB) < ref_lda (0.002 MB) < poly2_linear (0.003 MB) < decision_tree (0.023 MB) < mlp (0.067 MB) < v0.1_hgb (0.108 MB) < hist_gradient_boosting (0.114 MB) < random_forest (1.966 MB) < extra_trees (2.090 MB)
