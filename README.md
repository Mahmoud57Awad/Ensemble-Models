# Decision Tree & Random Forest – Model Comparison

## 1. Experimental Overview

In this project, we experimented with Decision Tree and Random Forest classifiers using the Breast Cancer dataset.

We performed three main experiments:

1. **Baseline Models:** Trained a baseline Decision Tree and a baseline Random Forest using default hyperparameters.
2. **Hyperparameter Tuning:** Applied GridSearchCV to optimize the Random Forest based on Malignant Recall.
3. **Overfitting Reduction:** Applied additional regularization through tree constraints and sampling parameters to reduce overfitting.

## 2. Random Forest Experiments

| Experiment                | Train Accuracy | Test Accuracy | Malignant Recall (Test) |
| ------------------------- | -------------: | ------------: | ----------------------: |
| Baseline Random Forest    |           100% |        95.61% |                     93% |
| Tuned Random Forest       |           100% |        95.61% |                     93% |
| Regularized Random Forest |         98.68% |        95.61% |                     93% |

## 3. Hyperparameter Tuning

We used `GridSearchCV` with 5-fold Stratified Cross-Validation.

The scoring metric was **Malignant Recall**, because detecting malignant cases is particularly important.

### Best Parameters – Tuned Random Forest

- `n_estimators = 100`
- `max_depth = 10`
- `max_features = 'sqrt'`
- `min_samples_split = 2`
- `min_samples_leaf = 1`

**Best Cross-Validation Recall: 95.88%**

## 4. Overfitting Reduction

To reduce overfitting, we introduced additional constraints:

- Reduced `max_depth` to limit tree complexity.
- Increased `min_samples_split` and `min_samples_leaf`.
- Introduced `max_samples = 0.7` to train each tree on a smaller sample.

### Best Parameters – Regularized Random Forest

- `n_estimators = 100`
- `max_depth = 5`
- `max_features = 'sqrt'`
- `min_samples_split = 5`
- `min_samples_leaf = 2`
- `max_samples = 0.7`

**Best Cross-Validation Recall: 94.71%**

## 5. Final Analysis

- Hyperparameter Tuning improved the Cross-Validation Malignant Recall compared to the regularized experiment.
- Regularization reduced Training Accuracy from 100% to 98.68%, indicating a smaller training-testing performance gap.
- Testing Accuracy remained unchanged at 95.61% across all three Random Forest experiments.
- Testing Malignant Recall also remained unchanged at approximately 93%.

## 6. Conclusion

The experiments demonstrated how Random Forest hyperparameters affect model complexity and generalization.

Although regularization reduced overfitting, it did not improve the final Testing Accuracy or Malignant Recall.

The results highlight the importance of evaluating models using multiple metrics rather than relying on Accuracy alone.
