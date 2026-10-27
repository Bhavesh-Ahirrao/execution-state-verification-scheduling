"""Budget-Constrained Verification Policy Scheduling and Pareto Evaluation.

This module implements verification scheduling mechanisms designed to minimize
verification cost subject to fixed empirical residual-harm constraints (gamma),
evaluating Hypothesis 2: policy utility of execution-state conditioning.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PolicyResult:
    """Evaluation result for a specific policy under a given target budget constraint."""
    policy_name: str
    target_residual_harm: float  # gamma constraint
    empirical_residual_harm: float  # actual R(pi) on test set
    verification_cost: float  # actual V(pi) on test set (fraction verified)
    threshold: Optional[float]  # calibrated decision threshold
    constraint_satisfied: bool  # whether R_test <= gamma (or within tolerance)


def compute_residual_harm(
    y_harmful: np.ndarray,
    is_verified: np.ndarray,
) -> float:
    """Computes empirical residual harm R(pi) = sum(Y * (1 - pi)) / sum(Y).

    Args:
        y_harmful (np.ndarray): Binary ground-truth harm indicator [M].
        is_verified (np.ndarray): Binary verification decision [M] (1=verified, 0=not).

    Returns:
        float: Fraction of harmful events that were left unverified in [0, 1].
    """
    total_harm = np.sum(y_harmful)
    if total_harm == 0:
        return 0.0
    unmitigated_harm = np.sum(y_harmful * (1 - is_verified))
    return float(unmitigated_harm / total_harm)


def compute_verification_cost(
    is_verified: np.ndarray,
    cost_weights: Optional[np.ndarray] = None,
) -> float:
    """Computes verification cost V(pi) = mean(is_verified * cost_weights).

    Args:
        is_verified (np.ndarray): Binary verification decisions [M].
        cost_weights (Optional[np.ndarray]): Per-decision cost weights (default: uniform 1.0).

    Returns:
        float: Average verification cost per sample/layer.
    """
    if cost_weights is None:
        return float(np.mean(is_verified))
    return float(np.sum(is_verified * cost_weights) / len(is_verified))


class VerificationPolicy:
    """Base interface for verification scheduling policies."""

    def __init__(self, name: str) -> None:
        self.name = name

    def calibrate(self, val_df: pd.DataFrame, target_residual_harm: float) -> None:
        """Calibrates policy threshold on validation set to satisfy R(val) <= gamma."""
        raise NotImplementedError

    def schedule(self, df: pd.DataFrame) -> np.ndarray:
        """Returns binary verification decisions [M] for each candidate event."""
        raise NotImplementedError

    def evaluate(
        self,
        test_df: pd.DataFrame,
        target_residual_harm: float,
        target_col: str = "is_harmful",
    ) -> PolicyResult:
        """Evaluates policy on test set after calibration."""
        is_verified = self.schedule(test_df)
        y_harm = test_df[target_col].to_numpy().astype(int)

        r_test = compute_residual_harm(y_harm, is_verified)
        v_test = compute_verification_cost(is_verified)
        threshold = getattr(self, "threshold", None)

        # Allow minor 2% numerical slack on empirical test set
        satisfied = bool(r_test <= (target_residual_harm + 0.02))

        return PolicyResult(
            policy_name=self.name,
            target_residual_harm=target_residual_harm,
            empirical_residual_harm=r_test,
            verification_cost=v_test,
            threshold=threshold,
            constraint_satisfied=satisfied,
        )


class UniformRandomPolicy(VerificationPolicy):
    """Baseline 1: Randomly verifies candidates with calibrated probability p."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__("uniform_random")
        self.verify_prob: float = 1.0
        self.rng = np.random.default_rng(seed)

    def calibrate(self, val_df: pd.DataFrame, target_residual_harm: float) -> None:
        # For uniform random, R = 1 - p. Thus p = 1 - gamma
        self.verify_prob = max(0.0, min(1.0, 1.0 - target_residual_harm))

    def schedule(self, df: pd.DataFrame) -> np.ndarray:
        return (self.rng.uniform(0.0, 1.0, size=len(df)) < self.verify_prob).astype(int)


class StaticLayerPolicy(VerificationPolicy):
    """Baseline 2: Protects layers ranked by offline empirical layer vulnerability."""

    def __init__(self) -> None:
        super().__init__("static_layer_priority")
        self.verified_layers: List[str] = []

    def calibrate(self, val_df: pd.DataFrame, target_residual_harm: float) -> None:
        y_harm = val_df["is_harmful"].to_numpy().astype(int)
        total_harm = np.sum(y_harm)
        if total_harm == 0:
            self.verified_layers = []
            return

        # Rank layers by total harm produced
        layer_harm = val_df.groupby("layer_name")["is_harmful"].sum().sort_values(ascending=False)
        self.verified_layers = []
        mitigated_harm = 0

        for layer, harm_count in layer_harm.items():
            self.verified_layers.append(layer)
            mitigated_harm += harm_count
            res_harm = (total_harm - mitigated_harm) / total_harm
            if res_harm <= target_residual_harm:
                break

    def schedule(self, df: pd.DataFrame) -> np.ndarray:
        return df["layer_name"].isin(self.verified_layers).to_numpy().astype(int)


class InputMarginPolicy(VerificationPolicy):
    """Baseline 3: Verifies samples with prediction margin below calibrated threshold."""

    def __init__(self) -> None:
        super().__init__("input_margin_priority")
        self.threshold: float = 0.0

    def calibrate(self, val_df: pd.DataFrame, target_residual_harm: float) -> None:
        # Smaller margin implies higher vulnerability -> verify when margin <= threshold
        margins = val_df["clean_top1_top2_margin"].to_numpy()
        y_harm = val_df["is_harmful"].to_numpy().astype(int)
        total_harm = np.sum(y_harm)
        if total_harm == 0:
            self.threshold = 0.0
            return

        sorted_indices = np.argsort(margins)  # ascending (lowest margins first)
        cumulative_mitigated = 0
        best_threshold = 1.0

        for idx in sorted_indices:
            cumulative_mitigated += y_harm[idx]
            res_harm = (total_harm - cumulative_mitigated) / total_harm
            if res_harm <= target_residual_harm:
                best_threshold = float(margins[idx])
                break

        self.threshold = best_threshold

    def schedule(self, df: pd.DataFrame) -> np.ndarray:
        return (df["clean_top1_top2_margin"].to_numpy() <= self.threshold).astype(int)


class RiskScoreThresholdPolicy(VerificationPolicy):
    """Model-based policy: Schedules verification when predicted risk >= calibrated threshold."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.threshold: float = 0.5
        self.risk_col: str = ""

    def set_risk_scores(self, risk_col: str) -> None:
        self.risk_col = risk_col

    def calibrate(self, val_df: pd.DataFrame, target_residual_harm: float) -> None:
        if not self.risk_col or self.risk_col not in val_df.columns:
            raise ValueError(f"Risk column {self.risk_col} not found in validation dataframe.")

        scores = val_df[self.risk_col].to_numpy()
        y_harm = val_df["is_harmful"].to_numpy().astype(int)
        total_harm = np.sum(y_harm)
        if total_harm == 0:
            self.threshold = 1.0
            return

        # Sort descending by risk score (highest risk verified first)
        sorted_indices = np.argsort(-scores)
        cumulative_mitigated = 0
        calibrated_threshold = 0.0

        for idx in sorted_indices:
            cumulative_mitigated += y_harm[idx]
            res_harm = (total_harm - cumulative_mitigated) / total_harm
            if res_harm <= target_residual_harm:
                calibrated_threshold = float(scores[idx])
                break

        self.threshold = calibrated_threshold

    def schedule(self, df: pd.DataFrame) -> np.ndarray:
        return (df[self.risk_col].to_numpy() >= self.threshold).astype(int)


def evaluate_pareto_frontier(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    risk_col_static_input: str,
    risk_col_state: str,
    target_budgets: List[float] = [0.01, 0.05, 0.10, 0.15, 0.20],
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluates all 5 policies across multiple residual harm targets (gamma).

    Args:
        val_df (pd.DataFrame): Validation set for threshold calibration.
        test_df (pd.DataFrame): Held-out test set for unbiased cost/harm measurement.
        risk_col_static_input (str): Predicted risk column from Model B (Static+Input).
        risk_col_state (str): Predicted risk column from Model C (Static+Input+State).
        target_budgets (List[float]): Fixed empirical residual harm targets (gamma).
        seed (int): Random seed.

    Returns:
        pd.DataFrame: Pareto evaluation records across policies and budgets.
    """
    records: List[Dict[str, Any]] = []

    policies: List[VerificationPolicy] = [
        UniformRandomPolicy(seed=seed),
        StaticLayerPolicy(),
        InputMarginPolicy(),
        RiskScoreThresholdPolicy("static_plus_input"),
        RiskScoreThresholdPolicy("state_conditioned_proposed"),
    ]

    policies[3].set_risk_scores(risk_col_static_input)
    policies[4].set_risk_scores(risk_col_state)

    for gamma in target_budgets:
        for policy in policies:
            policy.calibrate(val_df, target_residual_harm=gamma)
            res = policy.evaluate(test_df, target_residual_harm=gamma)
            records.append({
                "policy_name": res.policy_name,
                "target_gamma": res.target_residual_harm,
                "test_residual_harm": res.empirical_residual_harm,
                "test_verification_cost": res.verification_cost,
                "calibrated_threshold": res.threshold,
                "constraint_satisfied": res.constraint_satisfied,
            })

    return pd.DataFrame(records)
