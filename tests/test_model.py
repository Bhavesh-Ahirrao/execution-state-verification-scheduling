"""Automated Unit Tests for HookedResNet18 and Execution-State Feature Extraction."""

import pytest
import torch
from src.model import HookedResNet18


@pytest.fixture(scope="module")
def device() -> torch.device:
    """Fixture returning CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def hooked_model(device: torch.device) -> HookedResNet18:
    """Fixture returning an initialized HookedResNet18 instance."""
    model = HookedResNet18(num_classes=10, pretrained=False, cifar_stem=True, device=device)
    model.eval()
    return model


def test_model_instantiation(hooked_model: HookedResNet18, device: torch.device):
    """Verifies model loads properly on the target device."""
    assert hooked_model is not None
    assert hooked_model.num_classes == 10
    assert hooked_model.cifar_stem is True
    assert len(hooked_model.TARGET_LAYERS) == 4


def test_clean_forward_shape(hooked_model: HookedResNet18, device: torch.device):
    """Verifies that clean forward pass outputs logits with shape [B, 10] without NaNs."""
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 32, 32, device=device)

    with torch.no_grad():
        logits = hooked_model(dummy_input)

    assert logits.shape == (batch_size, 10)
    assert not torch.isnan(logits).any(), "Clean logits must not contain NaN"
    assert not torch.isinf(logits).any(), "Clean logits must not contain Inf"


def test_intermediate_activation_shapes(hooked_model: HookedResNet18, device: torch.device):
    """Verifies that forward hooks capture expected activation shapes for CIFAR-10."""
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 32, 32, device=device)

    with torch.no_grad():
        logits, state_features, raw_acts = hooked_model.forward_with_features(
            dummy_input, store_raw=True, compute_state_features=True
        )

    assert raw_acts is not None
    assert set(raw_acts.keys()) == set(hooked_model.TARGET_LAYERS)

    expected_shapes = {
        "layer1": (batch_size, 64, 32, 32),
        "layer2": (batch_size, 128, 16, 16),
        "layer3": (batch_size, 256, 8, 8),
        "layer4": (batch_size, 512, 4, 4),
    }

    for layer_name, expected_shape in expected_shapes.items():
        act = raw_acts[layer_name]
        assert act.shape == expected_shape, f"Mismatch in {layer_name}: expected {expected_shape}, got {act.shape}"
        assert not torch.isnan(act).any(), f"Activation in {layer_name} contains NaN"


def test_logit_invariance_with_hooks(hooked_model: HookedResNet18, device: torch.device):
    """Verifies that registering forward hooks does not perturb numerical outputs."""
    torch.manual_seed(42)
    dummy_input = torch.randn(2, 3, 32, 32, device=device)

    with torch.no_grad():
        standard_logits = hooked_model.forward(dummy_input)
        hooked_logits, _, _ = hooked_model.forward_with_features(
            dummy_input, store_raw=False, compute_state_features=True
        )

    assert torch.allclose(standard_logits, hooked_logits, atol=1e-6), "Hooks altered forward logits!"


def test_execution_state_features(hooked_model: HookedResNet18, device: torch.device):
    """Verifies the validity, bounds, and finiteness of clean execution-state statistics."""
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 32, 32, device=device)

    with torch.no_grad():
        _, state_features, _ = hooked_model.forward_with_features(
            dummy_input, store_raw=False, compute_state_features=True
        )

    required_keys = [
        "clean_activation_l2_norm",
        "clean_activation_variance",
        "clean_activation_sparsity_ratio",
        "clean_activation_max_abs",
        "clean_activation_saturation_ratio",
    ]

    for layer_name in hooked_model.TARGET_LAYERS:
        assert layer_name in state_features
        feat_dict = state_features[layer_name]
        for key in required_keys:
            assert key in feat_dict, f"Missing key {key} in {layer_name}"
            val = feat_dict[key]
            assert val.shape == (batch_size,), f"Expected shape ({batch_size},) for {key}, got {val.shape}"
            assert torch.isfinite(val).all(), f"Non-finite values found in {key} for {layer_name}"

            # Check boundary invariants
            if key == "clean_activation_sparsity_ratio":
                assert (val >= 0.0).all() and (val <= 1.0).all(), "Sparsity ratio must be in [0, 1]"
            if key == "clean_activation_saturation_ratio":
                assert (val >= 0.0).all() and (val <= 1.0).all(), "Saturation ratio must be in [0, 1]"
            if key in ("clean_activation_l2_norm", "clean_activation_max_abs", "clean_activation_variance"):
                assert (val >= 0.0).all(), f"{key} must be non-negative"


def test_static_features(hooked_model: HookedResNet18):
    """Verifies static offline feature extraction and monotonicity of depth."""
    static_dict = hooked_model.get_static_features()

    prev_depth = 0.0
    for layer_name in hooked_model.TARGET_LAYERS:
        assert layer_name in static_dict
        info = static_dict[layer_name]
        assert info["layer_depth_index"] > prev_depth, "Depth index must be strictly monotonically increasing"
        prev_depth = info["layer_depth_index"]
        assert info["layer_parameter_count"] > 0
        assert info["tensor_element_count"] > 0
        assert info["weight_frobenius_norm"] > 0.0


def test_input_features(hooked_model: HookedResNet18, device: torch.device):
    """Verifies input-level features (confidence, margin, entropy, input norm)."""
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 32, 32, device=device)

    with torch.no_grad():
        logits = hooked_model(dummy_input)
        input_feats = hooked_model.get_input_features(dummy_input, logits)

    assert "clean_top1_confidence" in input_feats
    assert "clean_top1_top2_margin" in input_feats
    assert "clean_predictive_entropy" in input_feats
    assert "input_frobenius_norm" in input_feats

    conf = input_feats["clean_top1_confidence"]
    margin = input_feats["clean_top1_top2_margin"]
    entropy = input_feats["clean_predictive_entropy"]

    assert conf.shape == (batch_size,)
    assert (conf >= 0.0).all() and (conf <= 1.0).all(), "Confidence must be in [0, 1]"
    assert (margin >= 0.0).all() and (margin <= 1.0).all(), "Margin must be in [0, 1]"
    assert (entropy >= 0.0).all(), "Entropy must be non-negative"


def test_memory_cleanup(hooked_model: HookedResNet18, device: torch.device):
    """Verifies that activation cache is properly freed to prevent GPU memory leaks."""
    dummy_input = torch.randn(2, 3, 32, 32, device=device)

    with torch.no_grad():
        hooked_model.forward_with_features(dummy_input, store_raw=True)
        assert len(hooked_model._raw_activations) == 4

        hooked_model.clear_activations()
        assert len(hooked_model._raw_activations) == 0
