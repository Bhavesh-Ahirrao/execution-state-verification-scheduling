"""Hardware-Accurate IEEE 754 Floating-Point Fault Injection Engine.

This module provides bit-accurate fault injection for PyTorch FP32 tensors using
in-place integer bitwise views without transferring data between host and device.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple
import random
import numpy as np
import torch


class BitType(str, Enum):
    """Categorization of IEEE 754 single-precision bit positions."""
    SIGN = "sign"
    EXPONENT = "exponent"
    MANTISSA = "mantissa"


def get_bit_type(bit_pos: int) -> BitType:
    """Returns the IEEE 754 component type for a given bit position (0 to 31).

    Args:
        bit_pos (int): Index from 0 (LSB) to 31 (MSB).

    Returns:
        BitType: SIGN, EXPONENT, or MANTISSA.
    """
    if not (0 <= bit_pos <= 31):
        raise ValueError(f"Bit position {bit_pos} out of range [0, 31]")
    if bit_pos == 31:
        return BitType.SIGN
    elif 23 <= bit_pos <= 30:
        return BitType.EXPONENT
    else:
        return BitType.MANTISSA


def get_sampling_propensities(strategy: str = "stratified") -> Dict[BitType, float]:
    """Returns sampling probabilities P_sampling(category) across bit types.

    Args:
        strategy (str): 'stratified' (1/3 each), 'exponent_enriched' (50% exp, 25% sign, 25% mantissa),
                        or 'uniform' (natural uniform bit distribution).

    Returns:
        Dict[BitType, float]: Sampling probabilities.
    """
    if strategy == "stratified":
        return {BitType.SIGN: 1.0 / 3.0, BitType.EXPONENT: 1.0 / 3.0, BitType.MANTISSA: 1.0 / 3.0}
    elif strategy == "exponent_enriched":
        return {BitType.SIGN: 0.25, BitType.EXPONENT: 0.50, BitType.MANTISSA: 0.25}
    elif strategy == "uniform":
        return {BitType.SIGN: 1.0 / 32.0, BitType.EXPONENT: 8.0 / 32.0, BitType.MANTISSA: 23.0 / 32.0}
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")


def get_natural_propensities() -> Dict[BitType, float]:
    """Returns physical IEEE 754 bit-type probabilities under uniform random bit flip."""
    return {BitType.SIGN: 1.0 / 32.0, BitType.EXPONENT: 8.0 / 32.0, BitType.MANTISSA: 23.0 / 32.0}


def compute_sampling_weight(bit_type: BitType, strategy: str = "stratified") -> float:
    """Computes survey sampling weight (inverse propensity weight) w_i = P_natural / P_sampling.

    Using this weight produces completely unbiased estimators of population harm rates
    and allows valid probability calibration even when oversampling rare critical bit types.
    """
    p_nat = get_natural_propensities()[bit_type]
    p_samp = get_sampling_propensities(strategy)[bit_type]
    return float(p_nat / p_samp)


@dataclass(frozen=True)
class FaultCoordinate:
    """Represents the exact physical memory location and bit of an injected fault."""
    layer_name: str
    sample_idx: int
    channel: int
    height: int
    width: int
    bit_pos: int
    bit_type: BitType


def inject_single_bit_flip(
    tensor: torch.Tensor,
    sample_idx: int,
    c: int,
    h: int,
    w: int,
    bit_pos: int,
) -> Tuple[float, float]:
    """Flips a single bit in a 4D float32 tensor in-place via bitwise XOR.

    Args:
        tensor (torch.Tensor): 4D Float32 tensor [B, C, H, W].
        sample_idx (int): Batch index.
        c (int): Channel index.
        h (int): Height index.
        w (int): Width index.
        bit_pos (int): Bit position [0, 31].

    Returns:
        Tuple[float, float]: (original_value, corrupted_value)
    """
    if tensor.dtype != torch.float32:
        raise TypeError(f"Target tensor must be float32, got {tensor.dtype}")
    if not (0 <= bit_pos <= 31):
        raise ValueError(f"Bit position {bit_pos} out of range [0, 31]")

    orig_val = float(tensor[sample_idx, c, h, w].item())

    # Two's complement 32-bit signed mask
    mask_val = -2147483648 if bit_pos == 31 else (1 << bit_pos)
    mask = torch.tensor(mask_val, dtype=torch.int32, device=tensor.device)

    # Reinterpret storage directly as int32 without copy
    int_view = tensor.view(torch.int32)
    int_view[sample_idx, c, h, w] = torch.bitwise_xor(int_view[sample_idx, c, h, w], mask)

    corrupted_val = float(tensor[sample_idx, c, h, w].item())
    return orig_val, corrupted_val


class FaultInjector:
    """Manages randomized and stratified fault sampling and application."""

    SIGN_BITS = [31]
    EXPONENT_BITS = list(range(23, 31))
    MANTISSA_BITS = list(range(0, 23))

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def sample_fault(
        self,
        layer_name: str,
        tensor_shape: Tuple[int, int, int, int],
        strategy: str = "stratified",
    ) -> FaultCoordinate:
        """Samples a single fault coordinate across spatial dimensions and bit positions.

        Args:
            layer_name (str): Target layer identifier.
            tensor_shape (Tuple[int, int, int, int]): Shape (B, C, H, W).
            strategy (str): 'stratified' (equal probability across sign, exp, mantissa)
                            or 'uniform' (uniform over all 32 bits).

        Returns:
            FaultCoordinate: Fully specified fault location.
        """
        B, C, H, W = tensor_shape

        sample_idx = self.rng.randint(0, B - 1)
        c = self.rng.randint(0, C - 1)
        h = self.rng.randint(0, H - 1)
        w = self.rng.randint(0, W - 1)

        if strategy == "stratified":
            # Equal probability of selecting sign, exponent, or mantissa category
            category = self.rng.choice([BitType.SIGN, BitType.EXPONENT, BitType.MANTISSA])
            if category == BitType.SIGN:
                bit_pos = 31
            elif category == BitType.EXPONENT:
                bit_pos = self.rng.choice(self.EXPONENT_BITS)
            else:
                bit_pos = self.rng.choice(self.MANTISSA_BITS)
        elif strategy == "exponent_enriched":
            # 50% exponent, 25% sign, 25% mantissa for heightened statistical precision
            roll = self.rng.random()
            if roll < 0.50:
                bit_pos = self.rng.choice(self.EXPONENT_BITS)
            elif roll < 0.75:
                bit_pos = 31
            else:
                bit_pos = self.rng.choice(self.MANTISSA_BITS)
        elif strategy == "uniform":
            bit_pos = self.rng.randint(0, 31)
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")

        bit_type = get_bit_type(bit_pos)

        return FaultCoordinate(
            layer_name=layer_name,
            sample_idx=sample_idx,
            channel=c,
            height=h,
            width=w,
            bit_pos=bit_pos,
            bit_type=bit_type,
        )

    def inject(
        self,
        tensor: torch.Tensor,
        coord: FaultCoordinate,
        in_place: bool = False,
    ) -> Tuple[torch.Tensor, float, float]:
        """Applies a fault coordinate to the provided tensor.

        Args:
            tensor (torch.Tensor): 4D activation tensor.
            coord (FaultCoordinate): Target coordinate and bit position.
            in_place (bool): If True, mutates tensor directly; if False, mutates a clone.

        Returns:
            Tuple[torch.Tensor, float, float]: (target_tensor, orig_val, corrupted_val)
        """
        target = tensor if in_place else tensor.clone()
        orig_val, corrupted_val = inject_single_bit_flip(
            target,
            coord.sample_idx,
            coord.channel,
            coord.height,
            coord.width,
            coord.bit_pos,
        )
        return target, orig_val, corrupted_val
