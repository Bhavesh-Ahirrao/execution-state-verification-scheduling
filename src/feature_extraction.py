"""Feature Extraction and Tabular Dataset Construction for Consequence Modeling.

This module structures clean static, input-level, and execution-state features
paired with ground-truth fault consequence labels, and enforces strict disjoint
train/val/test splitting to prevent data leakage.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch

from src.fault_injection import FaultCoordinate
from src.outcome_metrics import FaultOutcome


STATIC_FEATURE_NAMES = [
    "layer_depth_index",
    "layer_parameter_count",
    "tensor_element_count",
    "weight_frobenius_norm",
]

INPUT_FEATURE_NAMES = [
    "clean_top1_confidence",
    "clean_top1_top2_margin",
    "clean_predictive_entropy",
    "input_frobenius_norm",
]

STATE_FEATURE_NAMES = [
    "clean_activation_l2_norm",
    "clean_activation_variance",
    "clean_activation_sparsity_ratio",
    "clean_activation_max_abs",
    "clean_activation_saturation_ratio",
]

FAULT_FEATURE_NAMES = [
    "bit_pos",
    "is_sign_bit",
    "is_exponent_bit",
    "is_mantissa_bit",
]


class FeatureRecordBuilder:
    """Builds tabular feature records pairing features with fault outcomes."""

    def __init__(self) -> None:
        self.records: List[Dict[str, float]] = []

    def add_record(
        self,
        sample_id: int,
        layer_name: str,
        static_feats: Dict[str, float],
        input_feats: Dict[str, float],
        state_feats: Dict[str, float],
        fault_coord: FaultCoordinate,
        outcome: FaultOutcome,
        batch_idx: int = 0,
        sampling_weight: float = 1.0,
    ) -> None:
        """Appends a single flattened observation to the dataset.

        Args:
            sample_id (int): Unique identifier of the input sample.
            layer_name (str): Identifier of the target layer.
            static_feats (Dict[str, float]): Offline architecture metrics for layer.
            input_feats (Dict[str, float]): Clean input-level uncertainty metrics.
            state_feats (Dict[str, float]): Clean execution-state metrics for layer.
            fault_coord (FaultCoordinate): Injected fault parameters.
            outcome (FaultOutcome): Ground-truth outcome metrics.
            batch_idx (int): Index within the batch.
            sampling_weight (float): Inverse propensity sampling weight for unbiased estimation.
        """
        record: Dict[str, float] = {
            "sample_id": int(sample_id),
            "layer_name": str(layer_name),
            "sampling_weight": float(sampling_weight),
            # Fault parameters
            "bit_pos": float(fault_coord.bit_pos),
            "is_sign_bit": 1.0 if fault_coord.bit_type.value == "sign" else 0.0,
            "is_exponent_bit": 1.0 if fault_coord.bit_type.value == "exponent" else 0.0,
            "is_mantissa_bit": 1.0 if fault_coord.bit_type.value == "mantissa" else 0.0,
            "channel": float(fault_coord.channel),
            "height": float(fault_coord.height),
            "width": float(fault_coord.width),
        }

        # Add static features
        for k in STATIC_FEATURE_NAMES:
            record[k] = float(static_feats.get(k, 0.0))

        # Add input features
        for k in INPUT_FEATURE_NAMES:
            val = input_feats.get(k)
            record[k] = float(val[batch_idx].item() if isinstance(val, torch.Tensor) else val)

        # Add execution-state features
        for k in STATE_FEATURE_NAMES:
            val = state_feats.get(k)
            record[k] = float(val[batch_idx].item() if isinstance(val, torch.Tensor) else val)

        # Add outcome targets
        record["max_logit_disturbance"] = float(outcome.max_logit_disturbance[batch_idx].item())
        record["relative_disturbance"] = float(outcome.relative_disturbance[batch_idx].item())
        record["prediction_changed"] = 1.0 if outcome.prediction_changed[batch_idx].item() else 0.0
        record["is_non_finite"] = 1.0 if outcome.is_non_finite[batch_idx].item() else 0.0
        record["is_harmful"] = 1.0 if outcome.is_harmful[batch_idx].item() else 0.0

        self.records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        """Converts accumulated records to a Pandas DataFrame."""
        return pd.DataFrame(self.records)

    def clear(self) -> None:
        """Clears accumulated records."""
        self.records.clear()


def split_dataset_disjoint(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partitions dataset into disjoint splits based on unique input sample identities.

    This guarantees zero sample leakage between train, validation, and test splits.

    Args:
        df (pd.DataFrame): Full dataframe containing a 'sample_id' column.
        train_ratio (float): Fraction of samples for training.
        val_ratio (float): Fraction of samples for validation.
        test_ratio (float): Fraction of samples for testing.
        seed (int): Random seed for reproducible partitioning.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (train_df, val_df, test_df)
    """
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"Ratios must sum to 1.0, got {total}")

    unique_ids = df["sample_id"].unique()
    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(unique_ids)

    n_samples = len(shuffled_ids)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    train_ids = set(shuffled_ids[:n_train])
    val_ids = set(shuffled_ids[n_train : n_train + n_val])
    test_ids = set(shuffled_ids[n_train + n_val :])

    train_df = df[df["sample_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["sample_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["sample_id"].isin(test_ids)].reset_index(drop=True)

    return train_df, val_df, test_df
