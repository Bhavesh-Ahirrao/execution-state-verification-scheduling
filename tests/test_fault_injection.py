"""Automated Unit Tests for Bit-Level Fault Injection Engine."""

import pytest
import torch
from src.fault_injection import (
    BitType,
    FaultCoordinate,
    FaultInjector,
    get_bit_type,
    inject_single_bit_flip,
)


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_bit_type_categorization():
    """Verifies that IEEE 754 bit indices are properly mapped to sign, exponent, mantissa."""
    assert get_bit_type(31) == BitType.SIGN

    for b in range(23, 31):
        assert get_bit_type(b) == BitType.EXPONENT

    for b in range(0, 23):
        assert get_bit_type(b) == BitType.MANTISSA

    with pytest.raises(ValueError):
        get_bit_type(-1)

    with pytest.raises(ValueError):
        get_bit_type(32)


def test_sign_bit_flip(device: torch.device):
    """Verifies flipping sign bit 31 negates positive and negative values."""
    # +1.0 -> -1.0
    t = torch.tensor([[[[1.0]]]], dtype=torch.float32, device=device)
    orig, corrupt = inject_single_bit_flip(t, sample_idx=0, c=0, h=0, w=0, bit_pos=31)
    assert orig == 1.0
    assert corrupt == -1.0
    assert t[0, 0, 0, 0].item() == -1.0

    # -5.5 -> +5.5
    t2 = torch.tensor([[[[-5.5]]]], dtype=torch.float32, device=device)
    orig2, corrupt2 = inject_single_bit_flip(t2, sample_idx=0, c=0, h=0, w=0, bit_pos=31)
    assert orig2 == -5.5
    assert corrupt2 == 5.5


def test_exponent_bit_flip(device: torch.device):
    """Verifies flipping exponent bit 30 on 1.0 produces +infinity."""
    # 1.0 in FP32 is 0x3f800000. Flipping bit 30 gives 0x7f800000 (+inf)
    t = torch.tensor([[[[1.0]]]], dtype=torch.float32, device=device)
    orig, corrupt = inject_single_bit_flip(t, sample_idx=0, c=0, h=0, w=0, bit_pos=30)
    assert orig == 1.0
    assert torch.isinf(t[0, 0, 0, 0])
    assert t[0, 0, 0, 0].item() > 0  # +inf


def test_mantissa_bit_flip(device: torch.device):
    """Verifies flipping mantissa MSB (bit 22) on 1.0 produces 1.5."""
    # 1.0 in FP32 is 0x3f800000. Flipping bit 22 (highest mantissa bit 2^-1 = 0.5) gives 0x3fc00000 (1.5)
    t = torch.tensor([[[[1.0]]]], dtype=torch.float32, device=device)
    orig, corrupt = inject_single_bit_flip(t, sample_idx=0, c=0, h=0, w=0, bit_pos=22)
    assert orig == 1.0
    assert corrupt == 1.5


def test_selective_spatial_corruption(device: torch.device):
    """Verifies that injecting a bit flip only mutates the designated coordinate."""
    shape = (2, 4, 8, 8)
    t = torch.ones(shape, dtype=torch.float32, device=device)

    target_b, target_c, target_h, target_w = 1, 2, 3, 4
    orig, corrupt = inject_single_bit_flip(
        t, sample_idx=target_b, c=target_c, h=target_h, w=target_w, bit_pos=31
    )

    assert orig == 1.0
    assert corrupt == -1.0

    # Ensure all other elements remain exactly 1.0
    mask = torch.ones(shape, dtype=torch.bool, device=device)
    mask[target_b, target_c, target_h, target_w] = False
    assert (t[mask] == 1.0).all(), "Unrelated elements were corrupted!"


def test_injector_sampling_and_immutability(device: torch.device):
    """Verifies FaultInjector sampling methods and non-in-place safety."""
    injector = FaultInjector(seed=42)
    shape = (4, 16, 8, 8)

    # Test stratified sampling
    coord = injector.sample_fault("layer1", shape, strategy="stratified")
    assert 0 <= coord.sample_idx < 4
    assert 0 <= coord.channel < 16
    assert 0 <= coord.height < 8
    assert 0 <= coord.width < 8
    assert 0 <= coord.bit_pos <= 31
    assert coord.bit_type in (BitType.SIGN, BitType.EXPONENT, BitType.MANTISSA)

    # Test uniform sampling
    coord_u = injector.sample_fault("layer2", shape, strategy="uniform")
    assert 0 <= coord_u.bit_pos <= 31

    # Test out-of-place injection preserves original tensor
    orig_tensor = torch.zeros(shape, dtype=torch.float32, device=device)
    corrupted_tensor, orig_val, corrupted_val = injector.inject(
        orig_tensor, coord, in_place=False
    )

    # orig_tensor must remain untouched
    assert (orig_tensor == 0.0).all(), "Original tensor was mutated in out-of-place injection!"
    assert orig_val == 0.0
    assert corrupted_tensor[coord.sample_idx, coord.channel, coord.height, coord.width].item() == corrupted_val
