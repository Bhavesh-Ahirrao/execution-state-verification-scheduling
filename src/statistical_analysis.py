"""Statistical Analysis and Hypothesis Test Reporting.

This module provides structured statistical aggregation and reporting functions
to evaluate Hypothesis 1 (incremental predictive value) and Hypothesis 2
(policy utility / cost reduction under fixed empirical residual-harm constraints).
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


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


def clustered_bootstrap_indices(
    sample_ids: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> List[np.ndarray]:
    """Generates bootstrap index arrays clustered by sample_id to account for within-image dependence.

    Args:
        sample_ids (np.ndarray): Array of sample cluster identifiers.
        n_bootstraps (int): Number of bootstrap resamples.
        seed (int): Random seed.

    Returns:
        List[np.ndarray]: List of 1D integer index arrays for each bootstrap replicate.
    """
    unique_ids = np.unique(sample_ids)
    id_to_indices = {uid: np.where(sample_ids == uid)[0] for uid in unique_ids}
    rng = np.random.default_rng(seed)
    boot_indices = []

    for _ in range(n_bootstraps):
        sampled_ids = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        batch_idx = np.concatenate([id_to_indices[sid] for sid in sampled_ids])
        boot_indices.append(batch_idx)

    return boot_indices


def compute_clustered_bootstrap_ci(
    values: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Computes empirical percentile confidence interval [alpha/2, 1 - alpha/2].

    Args:
        values (np.ndarray): 1D array of bootstrap replicate estimates.
        alpha (float): Significance level (default 0.05 for 95% CI).

    Returns:
        Tuple[float, float]: (lower_bound, upper_bound)
    """
    lower = float(np.percentile(values, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
    return lower, upper


def compute_clustered_bootstrap_policy_delta(
    test_df: pd.DataFrame,
    baseline_decision: np.ndarray,
    proposed_decision: np.ndarray,
    target_col: str = "is_harmful",
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes point estimate, 95% clustered bootstrap CI, and one-sided p-value for Delta V = V_base - V_prop.

    Args:
        test_df (pd.DataFrame): Held-out test dataframe containing 'sample_id' and target_col.
        baseline_decision (np.ndarray): Binary verification decisions from baseline policy.
        proposed_decision (np.ndarray): Binary verification decisions from proposed policy.
        target_col (str): Column indicating ground truth harm.
        n_bootstraps (int): Bootstrap replications.
        seed (int): Random seed.

    Returns:
        Dict[str, Any]: Detailed cost savings, clustered CI, and p-value.
    """
    sample_ids = test_df["sample_id"].to_numpy()
    y_harm = test_df[target_col].to_numpy().astype(int)

    cost_base = float(np.mean(baseline_decision))
    cost_prop = float(np.mean(proposed_decision))
    delta_v_orig = cost_base - cost_prop

    total_h = np.sum(y_harm)
    harm_base = float(np.sum(y_harm * (1 - baseline_decision)) / total_h) if total_h > 0 else 0.0
    harm_prop = float(np.sum(y_harm * (1 - proposed_decision)) / total_h) if total_h > 0 else 0.0

    boot_indices = clustered_bootstrap_indices(sample_ids, n_bootstraps=n_bootstraps, seed=seed)
    delta_vs = []
    for b_idx in boot_indices:
        b_base_cost = np.mean(baseline_decision[b_idx])
        b_prop_cost = np.mean(proposed_decision[b_idx])
        delta_vs.append(b_base_cost - b_prop_cost)

    delta_vs = np.array(delta_vs)
    ci_lower, ci_upper = compute_clustered_bootstrap_ci(delta_vs, alpha=0.05)
    # One-sided p-value: probability that Delta V <= 0 (proposed saves no cost)
    p_value = float(np.mean(delta_vs <= 0.0))

    return {
        "baseline_cost": cost_base,
        "proposed_cost": cost_prop,
        "delta_v": delta_v_orig,
        "delta_v_ci_95": (ci_lower, ci_upper),
        "p_value": p_value,
        "relative_saving_pct": float((delta_v_orig / (cost_base + 1e-8)) * 100.0),
        "baseline_test_harm": harm_base,
        "proposed_test_harm": harm_prop,
    }


def compute_univariate_feature_importance(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "is_harmful",
) -> pd.DataFrame:
    """Computes univariate AUROC, Pearson r, and Spearman rho for each candidate feature.

    Args:
        df (pd.DataFrame): Tabular dataset.
        feature_cols (List[str]): List of feature column names.
        target_col (str): Binary ground truth label column.

    Returns:
        pd.DataFrame: Sorted feature ranking table.
    """
    y = df[target_col].to_numpy().astype(int)
    records = []

    for col in feature_cols:
        x = df[col].to_numpy()
        if len(np.unique(y)) >= 2 and len(np.unique(x)) > 1:
            auc_pos = float(roc_auc_score(y, x))
            auc_neg = float(roc_auc_score(y, -x))
            best_auc = max(auc_pos, auc_neg)
            pearson_r, pearson_p = stats.pearsonr(x, y)
            spearman_rho, spearman_p = stats.spearmanr(x, y)
        else:
            best_auc = 0.5
            pearson_r, pearson_p = 0.0, 1.0
            spearman_rho, spearman_p = 0.0, 1.0

        records.append({
            "feature": col,
            "univariate_auroc": best_auc,
            "pearson_r": float(pearson_r),
            "pearson_p": float(pearson_p),
            "spearman_rho": float(spearman_rho),
            "spearman_p": float(spearman_p),
        })

    return pd.DataFrame(records).sort_values("univariate_auroc", ascending=False).reset_index(drop=True)


def compute_feature_correlation_matrix(
    df: pd.DataFrame,
    feature_cols: List[str],
    method: str = "pearson",
) -> pd.DataFrame:
    """Computes pairwise correlation matrix between candidate features."""
    return df[feature_cols].corr(method=method)


def compute_operating_point_metrics(
    y_true: np.ndarray,
    is_verified: np.ndarray,
) -> Dict[str, float]:
    """Computes operational classification and safety metrics at a fixed operating threshold.

    Args:
        y_true (np.ndarray): Binary ground-truth harm labels (1 = Harmful, 0 = Benign).
        is_verified (np.ndarray): Binary verification actions (1 = Verified, 0 = Passed).

    Returns:
        Dict[str, float]: Operational metrics including recall, FPR, specificity, precision, F1, and verification rate.
    """
    tp = int(np.sum((y_true == 1) & (is_verified == 1)))
    fp = int(np.sum((y_true == 0) & (is_verified == 1)))
    fn = int(np.sum((y_true == 1) & (is_verified == 0)))
    tn = int(np.sum((y_true == 0) & (is_verified == 0)))

    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = float(tn / (fp + tn)) if (fp + tn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    verification_rate = float(np.mean(is_verified))
    residual_harm = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "recall_harm_mitigation": recall,
        "fpr": fpr,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "verification_rate": verification_rate,
        "residual_harm": residual_harm,
    }


def compare_policies_dual_safety(
    pareto_df: pd.DataFrame,
    gamma: float,
    baseline_policy: str = "static_plus_input",
    target_policy: str = "state_conditioned_proposed",
) -> Dict[str, Any]:
    """Compares policies under both Matched Empirical Harm and Matched Confidence-Bound Safety."""
    sub = pareto_df[abs(pareto_df["target_gamma"] - gamma) < 1e-4]
    base_row = sub[sub["policy_name"] == baseline_policy]
    target_row = sub[sub["policy_name"] == target_policy]

    if base_row.empty or target_row.empty:
        return {}

    b_r = base_row.iloc[0]
    t_r = target_row.iloc[0]

    # Comparison A: Matched Empirical Harm (R_test <= gamma)
    comp_a = {
        "baseline_cost": float(b_r["test_verification_cost"]),
        "proposed_cost": float(t_r["test_verification_cost"]),
        "cost_reduction_abs": float(b_r["test_verification_cost"] - t_r["test_verification_cost"]),
        "cost_reduction_pct": float(
            (b_r["test_verification_cost"] - t_r["test_verification_cost"]) / (b_r["test_verification_cost"] + 1e-8) * 100.0
        ),
        "baseline_harm": float(b_r["test_residual_harm"]),
        "proposed_harm": float(t_r["test_residual_harm"]),
        "both_satisfied": bool(b_r["constraint_satisfied"] and t_r["constraint_satisfied"]),
    }

    # Comparison B: Matched Confidence-Bound Safety (Upper CI <= gamma)
    comp_b = {
        "baseline_ci_upper": float(b_r["residual_harm_ci_upper"]),
        "proposed_ci_upper": float(t_r["residual_harm_ci_upper"]),
        "baseline_ci_satisfied": bool(b_r["residual_harm_ci_upper"] <= gamma),
        "proposed_ci_satisfied": bool(t_r["residual_harm_ci_upper"] <= gamma),
    }

    return {
        "target_gamma": gamma,
        "comparison_a_matched_empirical_harm": comp_a,
        "comparison_b_matched_confidence_bound": comp_b,
    }
