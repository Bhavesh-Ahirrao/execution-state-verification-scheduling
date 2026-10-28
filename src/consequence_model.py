"""Consequence Estimators and Incremental Predictive Value Evaluation.

This module implements nested predictive estimators (Static vs. Static+Input vs. 
Static+Input+Execution-State) to evaluate whether clean execution-state features 
provide statistically significant incremental predictive power for fault harm.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_extraction import (
    FAULT_FEATURE_NAMES,
    INPUT_FEATURE_NAMES,
    STATE_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
)


FEATURE_TIERS = {
    "static": STATIC_FEATURE_NAMES,
    "static_plus_input": STATIC_FEATURE_NAMES + INPUT_FEATURE_NAMES,
    "static_plus_input_plus_state": (
        STATIC_FEATURE_NAMES + INPUT_FEATURE_NAMES + STATE_FEATURE_NAMES
    ),
}

FEATURE_TIERS_POST_FAULT = {
    "static_with_bit": STATIC_FEATURE_NAMES + FAULT_FEATURE_NAMES,
    "static_plus_input_with_bit": STATIC_FEATURE_NAMES + FAULT_FEATURE_NAMES + INPUT_FEATURE_NAMES,
    "state_conditioned_with_bit": (
        STATIC_FEATURE_NAMES + FAULT_FEATURE_NAMES + INPUT_FEATURE_NAMES + STATE_FEATURE_NAMES
    ),
}


@dataclass(frozen=True)
class EvaluationMetrics:
    """Metrics for evaluating consequence prediction models."""
    auroc: float
    auprc: float
    brier_score: float
    num_samples: int
    positive_rate: float


class ConsequenceEstimator:
    """Wrapper for training and evaluating estimators across feature tiers."""

    def __init__(
        self,
        model_type: str = "logistic_regression",
        C: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.C = C
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None

    def _build_pipeline(self) -> Pipeline:
        if self.model_type == "logistic_regression":
            classifier = LogisticRegression(
                C=self.C,
                class_weight="balanced",
                max_iter=1000,
                random_state=self.random_state,
            )
            return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])
        elif self.model_type == "gradient_boosting":
            classifier = HistGradientBoostingClassifier(
                random_state=self.random_state,
                class_weight="balanced",
            )
            return Pipeline([("clf", classifier)])
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ConsequenceEstimator":
        """Fits the pipeline on tabular training features and labels."""
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            self._single_class = int(unique_classes[0]) if len(unique_classes) > 0 else 0
            self.pipeline = None
            return self

        self._single_class = None
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts probability of a harmful fault event P(Y=1 | X)."""
        if getattr(self, "_single_class", None) is not None:
            return np.full(len(X), float(self._single_class))
        if self.pipeline is None:
            raise RuntimeError("Estimator has not been fitted.")
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predicts discrete binary classification using given threshold."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


def evaluate_predictions(y_true: np.ndarray, y_pred_proba: np.ndarray) -> EvaluationMetrics:
    """Computes AUROC, AUPRC, and Brier score for probabilistic predictions.

    Args:
        y_true (np.ndarray): Binary ground-truth labels.
        y_pred_proba (np.ndarray): Predicted probability of positive class.

    Returns:
        EvaluationMetrics: Structured evaluation metrics.
    """
    pos_rate = float(np.mean(y_true))
    # Check if only one class is present in y_true
    if len(np.unique(y_true)) < 2:
        auroc = 0.5
        auprc = pos_rate
    else:
        auroc = float(roc_auc_score(y_true, y_pred_proba))
        auprc = float(average_precision_score(y_true, y_pred_proba))

    brier = float(brier_score_loss(y_true, y_pred_proba))

    return EvaluationMetrics(
        auroc=auroc,
        auprc=auprc,
        brier_score=brier,
        num_samples=len(y_true),
        positive_rate=pos_rate,
    )


def bootstrap_delta_auc(
    y_true: np.ndarray,
    proba_base: np.ndarray,
    proba_extended: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Tuple[float, Tuple[float, float], float]:
    """Computes bootstrap confidence interval and p-value for Delta AUROC.

    Args:
        y_true (np.ndarray): Binary ground truth labels.
        proba_base (np.ndarray): Predictions from baseline model.
        proba_extended (np.ndarray): Predictions from extended model.
        n_bootstraps (int): Number of bootstrap resamples.
        seed (int): Random seed.

    Returns:
        Tuple[float, Tuple[float, float], float]:
            (delta_auroc, (ci_lower, ci_upper), empirical_p_value)
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    delta_orig = float(roc_auc_score(y_true, proba_extended) - roc_auc_score(y_true, proba_base))

    deltas = []
    indices = np.arange(n)

    for _ in range(n_bootstraps):
        bs_idx = rng.choice(indices, size=n, replace=True)
        bs_y = y_true[bs_idx]
        if len(np.unique(bs_y)) < 2:
            continue
        auc_ext = roc_auc_score(bs_y, proba_extended[bs_idx])
        auc_base = roc_auc_score(bs_y, proba_base[bs_idx])
        deltas.append(auc_ext - auc_base)

    if not deltas:
        return delta_orig, (delta_orig, delta_orig), 1.0

    deltas = np.array(deltas)
    ci_lower = float(np.percentile(deltas, 2.5))
    ci_upper = float(np.percentile(deltas, 97.5))
    # One-sided empirical p-value for H1: delta > 0
    p_value = float(np.mean(deltas <= 0.0))

    return delta_orig, (ci_lower, ci_upper), p_value


def compare_nested_tiers(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_type: str = "logistic_regression",
    target_col: str = "is_harmful",
    n_bootstraps: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fits and compares Model A (Static), Model B (Static+Input), Model C (Static+Input+State).

    Args:
        train_df (pd.DataFrame): Training set.
        test_df (pd.DataFrame): Disjoint test set.
        model_type (str): 'logistic_regression' or 'gradient_boosting'.
        target_col (str): Target column name.
        n_bootstraps (int): Number of bootstrap resamples for delta test.
        seed (int): Random seed.

    Returns:
        Dict[str, Any]: Nested comparison results, metrics, deltas, and p-values.
    """
    y_train = train_df[target_col].to_numpy().astype(int)
    y_test = test_df[target_col].to_numpy().astype(int)

    results: Dict[str, Any] = {"model_type": model_type, "tiers": {}}
    pred_probas: Dict[str, np.ndarray] = {}

    for tier_name, feature_cols in FEATURE_TIERS.items():
        X_train = train_df[feature_cols]
        X_test = test_df[feature_cols]

        model = ConsequenceEstimator(model_type=model_type, random_state=seed)
        model.fit(X_train, y_train)

        probas = model.predict_proba(X_test)
        pred_probas[tier_name] = probas
        metrics = evaluate_predictions(y_test, probas)
        results["tiers"][tier_name] = metrics

    # Compute incremental value of Input features over Static features (Model B vs Model A)
    delta_input, ci_input, p_input = bootstrap_delta_auc(
        y_test,
        pred_probas["static"],
        pred_probas["static_plus_input"],
        n_bootstraps=n_bootstraps,
        seed=seed,
    )

    # Compute incremental value of State features over Static+Input features (Model C vs Model B)
    delta_state, ci_state, p_state = bootstrap_delta_auc(
        y_test,
        pred_probas["static_plus_input"],
        pred_probas["static_plus_input_plus_state"],
        n_bootstraps=n_bootstraps,
        seed=seed,
    )

    results["incremental_comparison"] = {
        "input_over_static": {
            "delta_auroc": delta_input,
            "ci_95": ci_input,
            "p_value": p_input,
        },
        "state_over_static_plus_input": {
            "delta_auroc": delta_state,
            "ci_95": ci_state,
            "p_value": p_state,
        },
    }

    return results
