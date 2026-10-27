"""Mathematical Outcome Metrics for Fault Consequence Quantification.

This module provides standardized, mathematically sound metric implementations
for measuring the divergence between clean and corrupted model outputs.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch


@dataclass(frozen=True)
class FaultOutcome:
    """Summary of fault outcome metrics for a single sample or batch."""
    max_logit_disturbance: torch.Tensor       # D_inf: [B]
    relative_disturbance: torch.Tensor        # D_rel: [B]
    prediction_changed: torch.Tensor          # Delta_pred: [B] (bool)
    is_non_finite: torch.Tensor               # Delta_non_finite: [B] (bool)
    is_harmful: torch.Tensor                  # Composite Y: [B] (bool)
    clean_top1_class: torch.Tensor            # argmax(y): [B]
    corrupted_top1_class: torch.Tensor        # argmax(y_corrupt): [B]


def max_absolute_logit_disturbance(
    y_clean: torch.Tensor,
    y_corrupt: torch.Tensor,
) -> torch.Tensor:
    """Computes peak absolute logit deviation: D_inf = max_k |y_k - y_tilde_k|.

    Args:
        y_clean (torch.Tensor): Clean logits [B, K].
        y_corrupt (torch.Tensor): Corrupted logits [B, K].

    Returns:
        torch.Tensor: L-infinity disturbance per sample [B].
    """
    diff = torch.abs(y_clean - y_corrupt)
    return torch.max(diff, dim=-1).values


def relative_output_disturbance(
    y_clean: torch.Tensor,
    y_corrupt: torch.Tensor,
    epsilon: float = 1e-7,
) -> torch.Tensor:
    """Computes relative L2 logit deviation: D_rel = ||y - y_tilde||_2 / (||y||_2 + eps).

    Args:
        y_clean (torch.Tensor): Clean logits [B, K].
        y_corrupt (torch.Tensor): Corrupted logits [B, K].
        epsilon (float): Denominator stabilization constant.

    Returns:
        torch.Tensor: Relative disturbance per sample [B].
    """
    l2_diff = torch.linalg.norm(y_clean - y_corrupt, dim=-1)
    clean_norm = torch.linalg.norm(y_clean, dim=-1) + epsilon
    return l2_diff / clean_norm


def prediction_label_change(
    y_clean: torch.Tensor,
    y_corrupt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Determines whether the top-1 discrete classification label changed.

    Args:
        y_clean (torch.Tensor): Clean logits [B, K].
        y_corrupt (torch.Tensor): Corrupted logits [B, K].

    Returns:
        Tuple: (label_changed [B] (bool), clean_class [B], corrupt_class [B])
    """
    clean_class = torch.argmax(y_clean, dim=-1)
    corrupt_class = torch.argmax(y_corrupt, dim=-1)
    changed = (clean_class != corrupt_class)
    return changed, clean_class, corrupt_class


def detect_non_finite(tensor: torch.Tensor) -> torch.Tensor:
    """Detects presence of NaN or Inf values in output logits.

    Args:
        tensor (torch.Tensor): Logits [B, K].

    Returns:
        torch.Tensor: Boolean tensor [B], True if sample contains NaN or Inf.
    """
    has_nan = torch.isnan(tensor).any(dim=-1)
    has_inf = torch.isinf(tensor).any(dim=-1)
    return has_nan | has_inf


def compute_fault_outcomes(
    y_clean: torch.Tensor,
    y_corrupt: torch.Tensor,
    tau_inf: float = 2.0,
    tau_rel: float = 0.2,
    epsilon: float = 1e-7,
) -> FaultOutcome:
    """Computes the full suite of outcome metrics and composite harm indicator.

    Args:
        y_clean (torch.Tensor): Clean logits [B, K].
        y_corrupt (torch.Tensor): Corrupted logits [B, K].
        tau_inf (float): Absolute disturbance threshold for harm.
        tau_rel (float): Relative disturbance threshold for harm.
        epsilon (float): Denominator stabilization factor.

    Returns:
        FaultOutcome: Structured dataclass with all metrics.
    """
    d_inf = max_absolute_logit_disturbance(y_clean, y_corrupt)
    d_rel = relative_output_disturbance(y_clean, y_corrupt, epsilon=epsilon)
    changed, clean_cls, corrupt_cls = prediction_label_change(y_clean, y_corrupt)
    non_finite = detect_non_finite(y_corrupt)

    # Composite harm definition:
    # 1. Top-1 prediction flip OR
    # 2. Non-finite values (NaN / Inf) OR
    # 3. Large absolute disturbance >= tau_inf OR
    # 4. Large relative disturbance >= tau_rel
    is_harmful = changed | non_finite | (d_inf >= tau_inf) | (d_rel >= tau_rel)

    return FaultOutcome(
        max_logit_disturbance=d_inf,
        relative_disturbance=d_rel,
        prediction_changed=changed,
        is_non_finite=non_finite,
        is_harmful=is_harmful,
        clean_top1_class=clean_cls,
        corrupted_top1_class=corrupt_cls,
    )
