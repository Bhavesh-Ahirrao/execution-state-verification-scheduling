"""Automated Unit Tests for Feature Extraction Pipeline and Consequence Estimators."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.consequence_model import (
    ConsequenceEstimator,
    bootstrap_delta_auc,
    compare_nested_tiers,
    evaluate_predictions,
)
from src.fault_injection import BitType, FaultCoordinate
from src.feature_extraction import (
    FAULT_FEATURE_NAMES,
    INPUT_FEATURE_NAMES,
    STATE_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
    FeatureRecordBuilder,
    split_dataset_disjoint,
)
from src.outcome_metrics import FaultOutcome


@pytest.fixture
def mock_dataset() -> pd.DataFrame:
    """Generates a synthetic DataFrame replicating extracted tabular features."""
    rng = np.random.default_rng(42)
    n_records = 200
    n_unique_samples = 40  # 5 records per input sample

    sample_ids = rng.choice(np.arange(n_unique_samples), size=n_records)
    layer_names = rng.choice(["layer1", "layer2", "layer3", "layer4"], size=n_records)

    data = {
        "sample_id": sample_ids,
        "layer_name": layer_names,
    }

    # Static features
    for name in STATIC_FEATURE_NAMES:
        data[name] = rng.uniform(0.1, 10.0, size=n_records)

    # Fault features
    data["bit_pos"] = rng.integers(0, 32, size=n_records)
    data["is_sign_bit"] = (data["bit_pos"] == 31).astype(float)
    data["is_exponent_bit"] = ((data["bit_pos"] >= 23) & (data["bit_pos"] <= 30)).astype(float)
    data["is_mantissa_bit"] = (data["bit_pos"] < 23).astype(float)

    # Input features
    for name in INPUT_FEATURE_NAMES:
        data[name] = rng.uniform(0.0, 1.0, size=n_records)

    # State features
    for name in STATE_FEATURE_NAMES:
        data[name] = rng.uniform(0.0, 5.0, size=n_records)

    # Ground truth harm label (partially correlated with exponent bit and state norm)
    logit = (
        3.0 * data["is_exponent_bit"]
        + 1.5 * data["clean_activation_l2_norm"]
        - 1.0 * data["clean_top1_top2_margin"]
        + rng.normal(0, 0.5, size=n_records)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    data["is_harmful"] = (prob >= 0.5).astype(float)

    return pd.DataFrame(data)


def test_feature_record_builder():
    """Verifies that FeatureRecordBuilder correctly flattens and packages features."""
    builder = FeatureRecordBuilder()

    static_feats = {
        "layer_depth_index": 0.25,
        "layer_parameter_count": 147456.0,
        "tensor_element_count": 65536.0,
        "weight_frobenius_norm": 24.5,
    }
    input_feats = {
        "clean_top1_confidence": torch.tensor([0.92]),
        "clean_top1_top2_margin": torch.tensor([0.85]),
        "clean_predictive_entropy": torch.tensor([0.22]),
        "input_frobenius_norm": torch.tensor([1.10]),
    }
    state_feats = {
        "clean_activation_l2_norm": torch.tensor([0.75]),
        "clean_activation_variance": torch.tensor([0.45]),
        "clean_activation_sparsity_ratio": torch.tensor([0.55]),
        "clean_activation_max_abs": torch.tensor([3.8]),
        "clean_activation_saturation_ratio": torch.tensor([0.02]),
    }
    coord = FaultCoordinate(
        layer_name="layer1",
        sample_idx=0,
        channel=3,
        height=10,
        width=12,
        bit_pos=28,
        bit_type=BitType.EXPONENT,
    )
    outcome = FaultOutcome(
        max_logit_disturbance=torch.tensor([4.5]),
        relative_disturbance=torch.tensor([0.6]),
        prediction_changed=torch.tensor([True]),
        is_non_finite=torch.tensor([False]),
        is_harmful=torch.tensor([True]),
        clean_top1_class=torch.tensor([3]),
        corrupted_top1_class=torch.tensor([7]),
    )

    builder.add_record(
        sample_id=101,
        layer_name="layer1",
        static_feats=static_feats,
        input_feats=input_feats,
        state_feats=state_feats,
        fault_coord=coord,
        outcome=outcome,
        batch_idx=0,
    )

    df = builder.to_dataframe()
    assert len(df) == 1
    assert df["sample_id"].iloc[0] == 101
    assert df["is_exponent_bit"].iloc[0] == 1.0
    assert df["clean_activation_l2_norm"].iloc[0] == 0.75
    assert df["is_harmful"].iloc[0] == 1.0


def test_split_dataset_disjoint(mock_dataset: pd.DataFrame):
    """Verifies that train, validation, and test splits have ZERO sample overlap."""
    train_df, val_df, test_df = split_dataset_disjoint(
        mock_dataset, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    train_ids = set(train_df["sample_id"])
    val_ids = set(val_df["sample_id"])
    test_ids = set(test_df["sample_id"])

    # Strict disjointness
    assert len(train_ids.intersection(val_ids)) == 0, "Train and Val contain shared sample_ids!"
    assert len(train_ids.intersection(test_ids)) == 0, "Train and Test contain shared sample_ids!"
    assert len(val_ids.intersection(test_ids)) == 0, "Val and Test contain shared sample_ids!"

    # Completeness
    all_split_ids = train_ids.union(val_ids).union(test_ids)
    assert all_split_ids == set(mock_dataset["sample_id"])


def test_consequence_estimator_fitting(mock_dataset: pd.DataFrame):
    """Verifies estimator training and calibrated probabilistic prediction."""
    train_df, _, test_df = split_dataset_disjoint(mock_dataset, train_ratio=0.7, seed=42)

    features = STATIC_FEATURE_NAMES + FAULT_FEATURE_NAMES
    X_train = train_df[features]
    y_train = train_df["is_harmful"].to_numpy().astype(int)
    X_test = test_df[features]
    y_test = test_df["is_harmful"].to_numpy().astype(int)

    # Test Logistic Regression
    lr = ConsequenceEstimator(model_type="logistic_regression", random_state=42)
    lr.fit(X_train, y_train)
    probs_lr = lr.predict_proba(X_test)
    assert len(probs_lr) == len(X_test)
    assert (probs_lr >= 0.0).all() and (probs_lr <= 1.0).all()

    # Test Gradient Boosting
    gb = ConsequenceEstimator(model_type="gradient_boosting", random_state=42)
    gb.fit(X_train, y_train)
    probs_gb = gb.predict_proba(X_test)
    assert len(probs_gb) == len(X_test)
    assert (probs_gb >= 0.0).all() and (probs_gb <= 1.0).all()


def test_evaluate_predictions():
    """Verifies AUROC, AUPRC, and Brier score computation."""
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0.1, 0.2, 0.8, 0.9, 0.7])

    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics.auroc == 1.0
    assert metrics.auprc == 1.0
    assert 0.0 <= metrics.brier_score <= 1.0
    assert metrics.num_samples == 5


def test_bootstrap_delta_auc():
    """Verifies bootstrap confidence interval for Delta AUROC."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0] * 5)
    proba_base = np.array([0.4, 0.5, 0.4, 0.6, 0.5, 0.7, 0.6, 0.4, 0.7, 0.5] * 5)
    # A clearly superior model
    proba_ext = np.array([0.1, 0.1, 0.2, 0.9, 0.9, 0.8, 0.9, 0.2, 0.9, 0.1] * 5)

    delta, (ci_low, ci_high), p_val = bootstrap_delta_auc(
        y_true, proba_base, proba_ext, n_bootstraps=100, seed=42
    )

    assert delta > 0.0, "Extended model should yield positive delta AUROC"
    assert ci_low <= ci_high
    assert 0.0 <= p_val <= 1.0


def test_compare_nested_tiers(mock_dataset: pd.DataFrame):
    """Verifies full comparative pipeline across Model A, B, and C."""
    train_df, _, test_df = split_dataset_disjoint(mock_dataset, train_ratio=0.7, seed=42)

    results = compare_nested_tiers(
        train_df, test_df, model_type="logistic_regression", n_bootstraps=50, seed=42
    )

    assert "tiers" in results
    assert "static" in results["tiers"]
    assert "static_plus_input" in results["tiers"]
    assert "static_plus_input_plus_state" in results["tiers"]
    assert "incremental_comparison" in results

    state_comp = results["incremental_comparison"]["state_over_static_plus_input"]
    assert "delta_auroc" in state_comp
    assert "ci_95" in state_comp
    assert "p_value" in state_comp
