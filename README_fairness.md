
# Fairness Utilities — INFO-H420

## Overview

This module implements the fairness metric and mitigation
technique used in Exercise 3 of the Responsible AI project.

- Fairness metric: Demographic Parity Difference (DPD)
- Mitigation technique: Intersectional Reweighing
- Protected attributes: Age and Sex
- Classifier: Logistic Regression
- Threshold optimization: Validation balanced accuracy

The module has been validated against the original
Exercise 3 implementation.

## Protected attribute encoding

Age:
- 0: Under 25 years old
- 1: 25 years old or older

Sex:
- 0: Female
- 1: Male

Income:
- 0: <=50K
- 1: >50K

## Dependencies

- numpy
- pandas
- scikit-learn

## Instructions for Exercise 5

### 1. Import the module

```python
import fairness_utils as fu
```

### 2. Compute reweighing weights

Use the privatized Age and Sex attributes from the
training dataset.

```python
private_weights = fu.compute_reweighing_weights(
    private_age_train,
    private_sex_train,
    y_train
)
```

### 3. Train the private + fair classifier

```python
private_fair_model = fu.train_fair_classifier(
    X_private_train,
    y_train,
    private_weights
)
```

### 4. Optimize the classification threshold

Use the private validation dataset.

```python
private_fair_threshold = fu.optimize_threshold(
    private_fair_model,
    X_private_valid,
    y_valid
)
```

### 5. Generate test predictions

```python
private_fair_predictions = fu.predict_with_threshold(
    private_fair_model,
    X_private_test,
    private_fair_threshold
)
```

### 6. Evaluate predictive performance

```python
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)

print("Accuracy:",
      accuracy_score(
          y_test, private_fair_predictions
      ))

print("Balanced accuracy:",
      balanced_accuracy_score(
          y_test, private_fair_predictions
      ))
```

### 7. Conduct the fairness audit

IMPORTANT: Use the ORIGINAL, non-privatized Age
and Sex attributes for fairness evaluation.

```python
private_fair_results = fu.evaluate_all_fairness(
    y_test,
    private_fair_predictions,
    original_age_test,
    original_sex_test
)
```

The original sensitive attributes must correspond
to the exact same test observations, in the same order.

### 8. Compare with Exercise 3

Reference results for the non-private fair classifier:

| Metric | Value |
|---|---:|
| Accuracy | 0.7678 |
| Balanced accuracy | 0.7940 |
| Age DPD | 0.2879 |
| Sex DPD | 0.2583 |
| Age x Sex DPD | 0.4035 |

Lower DPD values indicate smaller demographic disparities.

## Important considerations

- Use the same dataset splits as Exercise 1.
- Compute weights using training observations only.
- Optimize the threshold using validation data only.
- Evaluate final performance on the test dataset.
- Use privatized protected attributes during training.
- Use original protected attributes for the fairness audit.
- Preserve observation alignment throughout the pipeline.
- Investigate missing group-label combinations if the
  module generates a warning.
- Reweighing does not guarantee perfect demographic parity.

The variable names in these examples should be adapted
to the Exercise 4 and Exercise 5 implementations.

The module was validated on the original Exercise 3
dataset. Its behaviour on privatized data must still
be evaluated in Exercise 5.
