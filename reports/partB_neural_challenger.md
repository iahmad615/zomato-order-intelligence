# Part B — Neural Network Cancellation Challenger

## 1. Objective

A PyTorch multilayer perceptron (MLP) was developed as a neural-network challenger to the classical cancellation-risk classifier.

Both models use the same official Part A training and testing order IDs to ensure a fair comparison.

## 2. Dataset and Split

The clean dataset was restricted to the 11,960 order IDs included in the official Part A split.

| Split | Orders | Cancellation rate |
|---|---:|---:|
| Training | 7,176 | 6.55% |
| Validation | 2,392 | 6.52% |
| Testing | 2,392 | 6.56% |

The shared split assignments were loaded from:

`docs/partB/cancellation_split_ids.csv`

The split overlap audit passed. No order IDs were shared between training, validation and testing.

## 3. Features and Preprocessing

The neural network uses the same 12 input features as the classical cancellation model:

- City
- Number of items
- Order value
- Delivery distance
- Weather
- Payment mode
- Promotion usage
- Order hour
- Order day
- Weekend indicator
- Order month
- Time of day

Numerical features were median-imputed and standardized. Categorical features were imputed using the most frequent value and one-hot encoded.

The preprocessor was fitted only on training data and then applied to validation and test data.

Final transformed feature dimensions:

- Training: 7,176 × 24
- Validation: 2,392 × 24
- Testing: 2,392 × 24

## 4. Neural Network Architecture

The model is a feed-forward multilayer perceptron:

1. Input layer
2. Fully connected layer with 64 neurons
3. Batch normalization and ReLU
4. Fully connected layer with 32 neurons
5. Batch normalization and ReLU
6. Single-neuron output layer

Kaiming initialization was used for linear layers.

Training configuration:

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Device | CPU |
| Batch size | 256 |
| Maximum epochs | 60 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss | Weighted BCE with logits |
| Early stopping patience | 8 |
| Random seed | 42 |
| Early stopping metric | Validation Average Precision |

Class weighting was used to account for the minority cancellation class.

## 5. Training Results

Training stopped early at epoch 20.

| Result | Value |
|---|---:|
| Best epoch | 12 |
| Best validation Average Precision | 0.1809 |
| Selected threshold | 0.70 |

The threshold was selected using validation F1-score. The test set was not used for model selection or threshold tuning.

## 6. Final Test Evaluation

The neural model was evaluated on the same untouched 2,392-order test set used by the classical cancellation model.

| Metric | Test result |
|---|---:|
| Accuracy | 0.8783 |
| Average Precision | 0.2147 |
| ROC-AUC | 0.7345 |
| Precision | 0.2341 |
| Recall | 0.3758 |
| F1-score | 0.2885 |

### Confusion Matrix

| | Predicted completed | Predicted cancelled |
|---|---:|---:|
| Actual completed | 2,042 | 193 |
| Actual cancelled | 98 | 59 |

The model identified 59 of the 157 cancelled test orders.

## 7. Comparison with Classical Model

Both models were evaluated on identical test order IDs.

| Metric | Logistic Regression | Neural Network |
|---|---:|---:|
| Accuracy | 0.9009 | 0.8783 |
| Average Precision | 0.2252 | 0.2147 |
| ROC-AUC | 0.7563 | 0.7345 |
| Precision | 0.2753 | 0.2341 |
| Recall | 0.3121 | 0.3758 |
| F1-score | 0.2925 | 0.2885 |
| Threshold | 0.75 | 0.70 |

Logistic Regression performed better in Average Precision, ROC-AUC, accuracy, precision and F1-score.

The neural network achieved higher recall, identifying more cancelled orders at the cost of more false positives.

Therefore, Logistic Regression remains the overall preferred model based on the reported metrics, while the neural network provides a useful alternative when recall is prioritized.

## 8. Saved Artifacts

- `models/neural_cancellation.pt`
- `models/neural_cancellation_preprocessor.joblib`
- `docs/partB/neural_training_history.csv`
- `docs/partB/neural_threshold_comparison.csv`
- `docs/partB/neural_vs_classical_comparison.csv`
- `docs/partB/neural_test_ids.csv`

## 9. Conclusion

The PyTorch neural challenger achieved a test Average Precision of 0.2147 and ROC-AUC of 0.7345.

It did not outperform Logistic Regression overall on the shared test set. However, its higher recall demonstrates a different precision-recall trade-off.

The experiment confirms that a more complex neural architecture does not necessarily outperform a well-tuned classical baseline on this dataset.