
"""
Reusable fairness utilities for the INFO-H420
Responsible AI project.

Exercise 3: Fairness
Exercise 5: Privacy and Fairness

Fairness metric: Demographic Parity Difference
Mitigation technique: Intersectional Reweighing
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def create_intersectional_groups(age, sex):
    """
    Create intersectional protected groups from
    binary Age and Sex attributes.
    """
    age = np.asarray(age)
    sex = np.asarray(sex)

    if len(age) != len(sex):
        raise ValueError("Age and Sex must have equal lengths.")

    if not np.isin(age, [0, 1]).all():
        raise ValueError("Age must be binary.")

    if not np.isin(sex, [0, 1]).all():
        raise ValueError("Sex must be binary.")

    return (
        "Age_" + pd.Series(age).astype(int).astype(str)
        + "_Sex_" + pd.Series(sex).astype(int).astype(str)
    )


def evaluate_fairness(y_true, y_pred, groups, attribute_name):
    """
    Compute group selection rates and
    Demographic Parity Difference.
    """
    results = pd.DataFrame({
        "group": np.asarray(groups),
        "actual": np.asarray(y_true),
        "predicted": np.asarray(y_pred)
    })

    group_metrics = results.groupby("group").agg(
        count=("predicted", "size"),
        positive_predictions=("predicted", "sum"),
        selection_rate=("predicted", "mean")
    )

    dpd = (
        group_metrics["selection_rate"].max()
        - group_metrics["selection_rate"].min()
    )

    print(f"\n--- Fairness by {attribute_name} ---")
    print(group_metrics)
    print(f"Demographic Parity Difference: {dpd:.4f}")

    return dpd, group_metrics


def compute_reweighing_weights(age, sex, y_train):
    """
    Compute intersectional reweighing weights.

    Formula:
        w(a, y) = P(a) * P(y) / P(a, y)
    """
    groups = create_intersectional_groups(age, sex)

    labels = pd.Series(np.asarray(y_train))

    if len(groups) != len(labels):
        raise ValueError("Groups and labels must have equal lengths.")

    group_probs = groups.value_counts(normalize=True)
    label_probs = labels.value_counts(normalize=True)

    joint_probs = pd.crosstab(
        groups,
        labels,
        normalize="all"
    )

    # Check whether any group-label combination is absent
    if (joint_probs == 0).any().any():
        print(
            "Warning: Some group-label combinations "
            "are absent from the training data."
        )

    weights = np.array([
        group_probs.loc[group]
        * label_probs.loc[label]
        / joint_probs.loc[group, label]
        for group, label in zip(groups, labels)
    ])

    return weights


def train_fair_classifier(X_train, y_train, weights):
    """
    Train a Logistic Regression classifier using
    intersectional reweighing weights.
    """
    fair_model = LogisticRegression(max_iter=1000)

    fair_model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    return fair_model


def optimize_threshold(model, X_valid, y_valid):
    """
    Select the classification threshold that maximizes
    balanced accuracy on the validation dataset.
    """
    valid_scores = model.predict_proba(X_valid)[:, 1]

    thresholds = np.linspace(0.01, 0.99, 100)

    scores = []

    for threshold in thresholds:
        predictions = (
            valid_scores > threshold
        ).astype(int)

        scores.append(
            balanced_accuracy_score(y_valid, predictions)
        )

    return thresholds[np.argmax(scores)]


def predict_with_threshold(model, X, threshold):
    """
    Generate binary predictions using the selected
    classification threshold.
    """
    probabilities = model.predict_proba(X)[:, 1]

    return (probabilities > threshold).astype(int)


def evaluate_all_fairness(y_true, y_pred, age, sex):
    """
    Evaluate fairness for Age, Sex and their
    intersectional combination.
    """
    intersection = create_intersectional_groups(age, sex)

    age_dpd, age_metrics = evaluate_fairness(
        y_true, y_pred, age, "Age"
    )

    sex_dpd, sex_metrics = evaluate_fairness(
        y_true, y_pred, sex, "Sex"
    )

    intersection_dpd, intersection_metrics = evaluate_fairness(
        y_true, y_pred, intersection, "Age x Sex"
    )

    return {
        "age_dpd": age_dpd,
        "sex_dpd": sex_dpd,
        "intersection_dpd": intersection_dpd,
        "age_metrics": age_metrics,
        "sex_metrics": sex_metrics,
        "intersection_metrics": intersection_metrics
    }


def train_private_fair_classifier(X_train_private, y_train, age_real, sex_real):
    """
    Train a private+fair classifier using
    intersectional reweighing.

    The real sensitive attributes are used to compute
    fairness weights, while the classifier is trained
    on the private features.
    """

    weights = compute_reweighing_weights(
        age_real,
        sex_real,
        y_train
    )

    model = train_fair_classifier(
        X_train_private,
        y_train,
        weights
    )

    return model
