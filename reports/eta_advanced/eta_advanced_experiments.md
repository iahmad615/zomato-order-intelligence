# ETA Advanced Experiments

## Dataset
- Development rows: 8942
- Untouched test rows: 2235
- Random state: 42
- SHA-256: `3300f694f77e6bda309f8b12a296d6db43e12664998283f087b6f876dd27284b`

## Model comparison
| Experiment                     | Stage   |    MAE |   RMSE |     R2 |
|:-------------------------------|:--------|-------:|-------:|-------:|
| Lasso                          | Test    | 4.5328 | 5.8981 | 0.8255 |
| ElasticNet                     | Test    | 4.5332 | 5.8991 | 0.8254 |
| Ridge GridSearch               | Test    | 4.5335 | 5.9004 | 0.8253 |
| Ridge                          | Test    | 4.5335 | 5.9004 | 0.8253 |
| Linear Regression              | Test    | 4.5342 | 5.9009 | 0.8253 |
| XGBoost Early Stopping         | Test    | 4.6389 | 5.9859 | 0.8202 |
| Random Forest RandomizedSearch | Test    | 4.7364 | 6.0999 | 0.8133 |
| Random Forest OOB              | Test    | 4.7837 | 6.1655 | 0.8093 |
| KNN                            | Test    | 6.0103 | 7.7412 | 0.6993 |

## Cross-validation
| Model             |   CV_MAE |   CV_MAE_STD |   CV_R2 |
|:------------------|---------:|-------------:|--------:|
| Linear Regression |   4.6109 |       0.0589 |  0.8225 |
| KNN               |   6.2969 |       0.0666 |  0.6751 |
| Ridge             |   4.6108 |       0.059  |  0.8225 |
| Lasso             |   4.609  |       0.058  |  0.8225 |
| ElasticNet        |   4.6108 |       0.0592 |  0.8224 |

## Random Forest OOB
- OOB R2: 0.8065

## Ridge Grid Search
- Best parameters: `{'model__alpha': 10.0}`

## Random Forest Randomized Search
- Best parameters: `{'model__n_estimators': 250, 'model__min_samples_leaf': 3, 'model__max_features': 0.6, 'model__max_depth': 10}`

## XGBoost Early Stopping
- Best iteration: 177
- Best validation RMSE: 6.0041

## Artifact safety
- Existing API ETA model artifacts were not modified.
- All experiment outputs are saved separately.