"""Automated Unit Tests for Outcome Metrics and Composite Harm Detection."""

import pytest
import torch
from src.outcome_metrics import (
    compute_fault_outcomes,
    detect_non_finite,
    max_absolute_logit_disturbance,
    prediction_label_change,
    relative_output_disturbance,
)


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_max_absolute_logit_disturbance(device: torch.device):
    """Verifies D_inf calculation against known analytical differences."""
    y_clean = torch.tensor([[1.0, 2.0, 5.0], [0.0, 0.0, 0.0]], device=device)
    y_corrupt = torch.tensor([[1.0, 4.5, 5.0], [0.0, -3.2, 0.0]], device=device)

    d_inf = max_absolute_logit_disturbance(y_clean, y_corrupt)
    assert torch.allclose(d_inf, torch.tensor([2.5, 3.2], device=device), atol=1e-6)


def test_relative_output_disturbance(device: torch.device):
    """Verifies D_rel calculation and epsilon denominator stabilization."""
    # Standard vector
    y_clean = torch.tensor([[3.0, 4.0]], device=device)  # norm = 5.0
    y_corrupt = torch.tensor([[3.0, 5.0]], device=device)  # diff = [0, 1], norm = 1.0
    d_rel = relative_output_disturbance(y_clean, y_corrupt, epsilon=1e-7)
    expected = 1.0 / 5.0
    assert torch.allclose(d_rel, torch.tensor([expected], device=device), atol=1e-5)

    # Near-zero vector (preventing division by zero)
    zero_clean = torch.zeros((1, 5), device=device)
    delta_corrupt = torch.ones((1, 5), device=device)
    d_rel_zero = relative_output_disturbance(zero_clean, delta_corrupt, epsilon=1e-7)
    assert not torch.isnan(d_rel_zero).any()
    assert not torch.isinf(d_rel_zero).any()
    assert d_rel_zero.item() > 0.0


def test_prediction_label_change(device: torch.device):
    """Verifies top-1 classification change detection."""
    # Sample 0: class 0 remains class 0 (no flip)
    # Sample 1: class 1 flips to class 2 (flip)
    y_clean = torch.tensor([[10.0, 2.0, 1.0], [1.0, 8.0, 3.0]], device=device)
    y_corrupt = torch.tensor([[9.0, 2.0, 1.0], [1.0, 2.0, 9.0]], device=device)

    changed, clean_cls, corrupt_cls = prediction_label_change(y_clean, y_corrupt)

    assert not changed[0].item()
    assert changed[1].item()
    assert clean_cls[0].item() == 0 and corrupt_cls[0].item() == 0
    assert clean_cls[1].item() == 1 and corrupt_cls[1].item() == 2


def test_detect_non_finite(device: torch.device):
    """Verifies detection of NaN and Inf values in output tensors."""
    finite = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    with_nan = torch.tensor([[1.0, float("nan"), 3.0]], device=device)
    with_pos_inf = torch.tensor([[float("inf"), 2.0, 3.0]], device=device)
    with_neg_inf = torch.tensor([[1.0, float("-inf"), 3.0]], device=device)

    assert not detect_non_finite(finite)[0].item()
    assert detect_non_finite(with_nan)[0].item()
    assert detect_non_finite(with_pos_inf)[0].item()
    assert detect_non_finite(with_neg_inf)[0].item()


def test_composite_harmful_event(device: torch.device):
    """Verifies composite harmful fault indicator under distinct triggers."""
    # Sample 0: Benign (no flip, finite, D_inf < 2.0, D_rel < 0.2)
    # Sample 1: Harmful due to D_inf >= 2.0
    # Sample 2: Harmful due to label flip
    # Sample 3: Harmful due to non-finite NaN
    y_clean = torch.tensor([
        [10.0, 2.0, 1.0],
        [10.0, 2.0, 1.0],
        [10.0, 2.0, 1.0],
        [10.0, 2.0, 1.0],
    ], device=device)

    y_corrupt = torch.tensor([
        [9.9, 2.0, 1.0],              # D_inf = 0.1 (Benign)
        [7.5, 2.0, 1.0],              # D_inf = 2.5 (Harmful by D_inf)
        [2.0, 10.0, 1.0],             # Label flips to class 1 (Harmful)
        [float("nan"), 2.0, 1.0],     # NaN (Harmful)
    ], device=device)

    outcomes = compute_fault_outcomes(y_clean, y_corrupt, tau_inf=2.0, tau_rel=0.2)

    assert not outcomes.is_harmful[0].item(), "Sample 0 should be benign"
    assert outcomes.is_harmful[1].item(), "Sample 1 should be harmful by D_inf"
    assert outcomes.is_harmful[2].item(), "Sample 2 should be harmful by label flip"
    assert outcomes.is_harmful[3].item(), "Sample 3 should be harmful by NaN"
