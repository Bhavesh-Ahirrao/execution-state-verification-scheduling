"""Automated Unit Tests for Verification Policy Evaluation and Residual-Harm Constraints."""

from typing import Tuple
import numpy as np
import pandas as pd
import pytest

from src.policy_evaluation import (
    InputMarginPolicy,
    PolicyResult,
    RiskScoreThresholdPolicy,
    StaticLayerPolicy,
    UniformRandomPolicy,
    compute_residual_harm,
    compute_verification_cost,
    evaluate_pareto_frontier,
)
from src.statistical_analysis import summarize_policy_cost_savings


@pytest.fixture
def mock_policy_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generates synthetic validation and test DataFrames for policy evaluation."""
    rng = np.random.default_rng(42)

    def create_df(n_rows: int) -> pd.DataFrame:
        layers = rng.choice(["layer1", "layer2", "layer3", "layer4"], size=n_rows)
        margins = rng.uniform(0.0, 1.0, size=n_rows)

        # Static + Input risk score (e.g. layer depth + low margin)
        layer_risk = {"layer1": 0.1, "layer2": 0.2, "layer3": 0.3, "layer4": 0.5}
        base_risk = np.array([layer_risk[l] for l in layers]) + (1.0 - margins) * 0.4
        risk_static_input = 1.0 / (1.0 + np.exp(-base_risk * 4.0 + 2.0))

        # Proposed State-conditioned risk score (more accurate with activation variance)
        state_var = rng.uniform(0.0, 3.0, size=n_rows)
        true_latent = base_risk + state_var * 0.4
        risk_state = 1.0 / (1.0 + np.exp(-true_latent * 4.0 + 2.0))

        # Ground truth harm generated primarily by true_latent
        prob_harm = 1.0 / (1.0 + np.exp(-true_latent * 5.0 + 2.5))
        is_harmful = (rng.uniform(0.0, 1.0, size=n_rows) < prob_harm).astype(int)

        return pd.DataFrame({
            "layer_name": layers,
            "clean_top1_top2_margin": margins,
            "risk_static_input": risk_static_input,
            "risk_state": risk_state,
            "is_harmful": is_harmful,
        })

    val_df = create_df(300)
    test_df = create_df(300)
    return val_df, test_df


def test_residual_harm_and_cost_calculation():
    """Verifies fundamental mathematical properties of residual harm and cost."""
    y_harm = np.array([1, 1, 1, 0, 0])

    # All verified -> R = 0.0, V = 1.0
    all_verified = np.ones(5, dtype=int)
    assert compute_residual_harm(y_harm, all_verified) == 0.0
    assert compute_verification_cost(all_verified) == 1.0

    # None verified -> R = 1.0, V = 0.0
    none_verified = np.zeros(5, dtype=int)
    assert compute_residual_harm(y_harm, none_verified) == 1.0
    assert compute_verification_cost(none_verified) == 0.0

    # Partial verification: verify 2 out of 3 harmful events (1 unmitigated)
    # verify indices 0, 1 (harmful), 3 (benign) -> total verified = 3, unmitigated harm = 1
    partial = np.array([1, 1, 0, 1, 0])
    assert pytest.approx(compute_residual_harm(y_harm, partial), 1e-5) == (1.0 / 3.0)
    assert pytest.approx(compute_verification_cost(partial), 1e-5) == (3.0 / 5.0)


def test_uniform_random_policy(mock_policy_data: Tuple[pd.DataFrame, pd.DataFrame]):
    """Verifies that UniformRandomPolicy calibrates verification probability properly."""
    val_df, test_df = mock_policy_data
    policy = UniformRandomPolicy(seed=42)

    gamma = 0.10
    policy.calibrate(val_df, target_residual_harm=gamma)
    assert policy.verify_prob == pytest.approx(0.90, 1e-4)

    result = policy.evaluate(test_df, target_residual_harm=gamma)
    assert isinstance(result, PolicyResult)
    assert 0.0 <= result.empirical_residual_harm <= 1.0
    assert 0.0 <= result.verification_cost <= 1.0


def test_static_layer_policy(mock_policy_data: Tuple[pd.DataFrame, pd.DataFrame]):
    """Verifies that StaticLayerPolicy selects most vulnerable layers."""
    val_df, test_df = mock_policy_data
    policy = StaticLayerPolicy()

    gamma = 0.20
    policy.calibrate(val_df, target_residual_harm=gamma)
    assert len(policy.verified_layers) > 0

    result = policy.evaluate(test_df, target_residual_harm=gamma)
    assert 0.0 <= result.verification_cost <= 1.0


def test_input_margin_policy(mock_policy_data: Tuple[pd.DataFrame, pd.DataFrame]):
    """Verifies that InputMarginPolicy calibrates a valid margin cutoff."""
    val_df, test_df = mock_policy_data
    policy = InputMarginPolicy()

    gamma = 0.15
    policy.calibrate(val_df, target_residual_harm=gamma)
    assert 0.0 <= policy.threshold <= 1.0

    result = policy.evaluate(test_df, target_residual_harm=gamma)
    assert 0.0 <= result.verification_cost <= 1.0


def test_risk_score_threshold_policy(mock_policy_data: Tuple[pd.DataFrame, pd.DataFrame]):
    """Verifies model-based risk score threshold calibration and evaluation."""
    val_df, test_df = mock_policy_data
    policy = RiskScoreThresholdPolicy("state_conditioned_proposed")
    policy.set_risk_scores("risk_state")

    gamma = 0.10
    policy.calibrate(val_df, target_residual_harm=gamma)
    assert 0.0 <= policy.threshold <= 1.0

    result = policy.evaluate(test_df, target_residual_harm=gamma)
    assert result.constraint_satisfied or result.empirical_residual_harm <= (gamma + 0.05)


def test_evaluate_pareto_frontier_and_savings(mock_policy_data: Tuple[pd.DataFrame, pd.DataFrame]):
    """Verifies end-to-end Pareto frontier evaluation and cost savings computation."""
    val_df, test_df = mock_policy_data
    budgets = [0.05, 0.10, 0.20]

    pareto_df = evaluate_pareto_frontier(
        val_df=val_df,
        test_df=test_df,
        risk_col_static_input="risk_static_input",
        risk_col_state="risk_state",
        target_budgets=budgets,
        seed=42,
    )

    assert len(pareto_df) == len(budgets) * 5
    assert set(pareto_df["policy_name"].unique()) == {
        "uniform_random",
        "static_layer_priority",
        "input_margin_priority",
        "static_plus_input",
        "state_conditioned_proposed",
    }

    # Verify summary of savings
    savings_df = summarize_policy_cost_savings(
        pareto_df,
        baseline_policy="static_plus_input",
        target_policy="state_conditioned_proposed",
    )
    assert len(savings_df) == len(budgets)
    assert "absolute_cost_reduction" in savings_df.columns
    assert "relative_cost_reduction_pct" in savings_df.columns
