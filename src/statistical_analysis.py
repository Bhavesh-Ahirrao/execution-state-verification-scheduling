"""Statistical Analysis and Hypothesis Test Reporting.

This module provides structured statistical aggregation and reporting functions
to evaluate Hypothesis 1 (incremental predictive value) and Hypothesis 2
(policy utility / cost reduction under fixed empirical residual-harm constraints).
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def summarize_predictive_results(comparison_results: Dict[str, Any]) -> pd.DataFrame:
    """Summarizes predictive performance metrics across nested tiers into a clean DataFrame.

    Args:
        comparison_results (Dict[str, Any]): Output dictionary from compare_nested_tiers.

    Returns:
        pd.DataFrame: Structured table of AUROC, AUPRC, and Brier scores.
    """
    tiers = comparison_results.get("tiers", {})
    records = []

    for tier_name, metrics in tiers.items():
        records.append({
            "feature_tier": tier_name,
            "auroc": metrics.auroc,
            "auprc": metrics.auprc,
            "brier_score": metrics.brier_score,
            "sample_count": metrics.num_samples,
            "positive_rate": metrics.positive_rate,
        })

    return pd.DataFrame(records)


def summarize_policy_cost_savings(
    pareto_df: pd.DataFrame,
    baseline_policy: str = "static_plus_input",
    target_policy: str = "state_conditioned_proposed",
) -> pd.DataFrame:
    """Computes verification cost savings of the proposed policy over a baseline policy.

    Args:
        pareto_df (pd.DataFrame): Output from evaluate_pareto_frontier.
        baseline_policy (str): Reference policy name.
        target_policy (str): Proposed policy name.

    Returns:
        pd.DataFrame: Table of cost savings per target gamma.
    """
    savings_records = []
    gammas = pareto_df["target_gamma"].unique()

    for gamma in gammas:
        sub = pareto_df[pareto_df["target_gamma"] == gamma]
        base_row = sub[sub["policy_name"] == baseline_policy]
        target_row = sub[sub["policy_name"] == target_policy]

        if base_row.empty or target_row.empty:
            continue

        base_cost = base_row["test_verification_cost"].iloc[0]
        target_cost = target_row["test_verification_cost"].iloc[0]
        base_harm = base_row["test_residual_harm"].iloc[0]
        target_harm = target_row["test_residual_harm"].iloc[0]
        base_sat = bool(base_row["constraint_satisfied"].iloc[0]) if "constraint_satisfied" in base_row else False
        target_sat = bool(target_row["constraint_satisfied"].iloc[0]) if "constraint_satisfied" in target_row else False

        abs_saving = base_cost - target_cost
        rel_saving = (abs_saving / (base_cost + 1e-8)) * 100.0

        savings_records.append({
            "target_gamma": gamma,
            "baseline_cost": base_cost,
            "proposed_cost": target_cost,
            "absolute_cost_reduction": abs_saving,
            "relative_cost_reduction_pct": rel_saving,
            "baseline_test_harm": base_harm,
            "proposed_test_harm": target_harm,
            "baseline_satisfied": base_sat,
            "proposed_satisfied": target_sat,
            "valid_same_constraint_comparison": (base_sat and target_sat),
        })

    return pd.DataFrame(savings_records)
