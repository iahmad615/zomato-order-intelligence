# ETA Artifact and Residual Audit

Audit timestamp UTC: 2026-12-19T19:25:36.504743+00:00

## Evaluation summary

| scenario   | model_file                 | model_sha256                                                     | model_size_bytes | model_size_mb | test_dataset_sha256                                              | test_rows | MAE      | RMSE     | R2       |
| ---------- | -------------------------- | ---------------------------------------------------------------- | ---------------- | ------------- | ---------------------------------------------------------------- | --------- | -------- | -------- | -------- |
| Scenario A | eta_order_placement.joblib | 1fb319684eb130cc0c2b60cdf9d371aebe99be4da326f76144a651dd320cd138 | 6778             | 0.0065        | f933cf423e3e8b7ac8747b51e6759bc594c844b7da36c869f70d7d3c773fb93d | 2235      | 4.531046 | 5.898116 | 0.825462 |
| Scenario B | eta_updated.joblib         | 41c825ab5729e890d652030be25983ac8c9acb710dd5eaacfc96ca945fdfbaff | 6986             | 0.0067        | f933cf423e3e8b7ac8747b51e6759bc594c844b7da36c869f70d7d3c773fb93d | 2235      | 3.471182 | 4.742967 | 0.887134 |

## City-wise residual analysis

| scenario   | city      | test_orders | MAE    | mean_residual |
| ---------- | --------- | ----------- | ------ | ------------- |
| Scenario A | Bengaluru | 485         | 4.6051 | 0.0127        |
| Scenario A | Delhi     | 425         | 4.4428 | 0.4257        |
| Scenario A | Hyderabad | 397         | 4.1841 | 0.1132        |
| Scenario A | Mumbai    | 496         | 4.6224 | 0.2617        |
| Scenario A | Pune      | 432         | 4.7486 | -0.6741       |
| Scenario B | Bengaluru | 485         | 3.5051 | 0.0668        |
| Scenario B | Delhi     | 425         | 3.3614 | 0.3048        |
| Scenario B | Hyderabad | 397         | 3.3939 | -0.0364       |
| Scenario B | Mumbai    | 496         | 3.4958 | 0.106         |
| Scenario B | Pune      | 432         | 3.5838 | -0.5159       |

## Distance-wise residual analysis

| scenario   | distance_band | test_orders | MAE    | mean_residual |
| ---------- | ------------- | ----------- | ------ | ------------- |
| Scenario A | 0-2 km        | 521         | 4.0123 | 0.2714        |
| Scenario A | 2-5 km        | 1114        | 4.6954 | 0.0468        |
| Scenario A | 5-10 km       | 516         | 4.6216 | -0.3853       |
| Scenario A | 10+ km        | 84          | 5.0119 | 0.9041        |
| Scenario B | 0-2 km        | 521         | 2.7498 | -0.1937       |
| Scenario B | 2-5 km        | 1114        | 3.5824 | 0.0868        |
| Scenario B | 5-10 km       | 516         | 3.7698 | -0.101        |
| Scenario B | 10+ km        | 84          | 4.636  | 0.3993        |

## Reproducibility

- Test dataset SHA-256: `f933cf423e3e8b7ac8747b51e6759bc594c844b7da36c869f70d7d3c773fb93d`
- Model SHA-256 and file sizes are recorded in `docs/partB/eta_artifact_hash_report.csv`.
- Experiment history: `experiments/experiment_log.csv`.
- Existing models were evaluated without retraining or overwriting.
