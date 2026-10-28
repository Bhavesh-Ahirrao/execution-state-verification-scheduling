"""End-to-End Experiment Execution Pipeline.

Orchestrates:
  1. Clean baseline inference (EXP_001).
  2. Controlled bit-level fault injection profiling (EXP_002).
  3. Feature extraction and disjoint splitting.
  4. Consequence model training & incremental value hypothesis test (EXP_003).
  5. Budget-constrained verification policy evaluation & Pareto curve generation (EXP_004).
  6. Machine-readable artifact serialization and Pareto plotting.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms

from src.consequence_model import (
    ConsequenceEstimator,
    compare_nested_tiers,
    evaluate_predictions,
)
from src.fault_injection import BitType, FaultCoordinate, FaultInjector
from src.feature_extraction import (
    FeatureRecordBuilder,
    split_dataset_disjoint,
)
from src.model import HookedResNet18
from src.outcome_metrics import compute_fault_outcomes
from src.policy_evaluation import evaluate_pareto_frontier
from src.statistical_analysis import summarize_policy_cost_savings


def get_dataset(
    num_samples: int = 500,
    use_synthetic: bool = False,
    data_dir: str = "./data",
    seed: int = 42,
) -> TensorDataset:
    """Provides CIFAR-10 test subset or deterministic synthetic images of identical dimensions."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    if not use_synthetic and os.path.exists(os.path.join(data_dir, "cifar10_test.parquet")):
        import io
        from PIL import Image
        df = pd.read_parquet(os.path.join(data_dir, "cifar10_test.parquet"))
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        indices = np_rng.choice(len(df), size=min(num_samples, len(df)), replace=False)
        subset_images = []
        subset_labels = []
        for idx in indices:
            im = Image.open(io.BytesIO(df["img"].iloc[idx]["bytes"])).convert("RGB")
            subset_images.append(transform(im))
            subset_labels.append(df["label"].iloc[idx])
        return TensorDataset(torch.stack(subset_images), torch.tensor(subset_labels, dtype=torch.long))

    if not use_synthetic and os.path.exists(os.path.join(data_dir, "cifar-10-batches-py")):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=False, transform=transform)
        indices = np_rng.choice(len(ds), size=min(num_samples, len(ds)), replace=False)
        subset_images = torch.stack([ds[i][0] for i in indices])
        subset_labels = torch.tensor([ds[i][1] for i in indices], dtype=torch.long)
        return TensorDataset(subset_images, subset_labels)

    # Deterministic synthetic CIFAR-10 batch with spatial correlations
    # Simulates smooth natural image spatial statistics
    images = torch.randn(num_samples, 3, 32, 32)
    # Apply Gaussian smoothing blur to emulate natural image frequency spectrum
    gaussian_kernel = torch.ones(1, 1, 3, 3) / 9.0
    for c in range(3):
        images[:, c:c+1] = torch.nn.functional.conv2d(images[:, c:c+1], gaussian_kernel, padding=1)

    labels = torch.randint(0, 10, (num_samples,), dtype=torch.long)
    return TensorDataset(images, labels)


def run_clean_baseline(
    model: HookedResNet18,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Stage 1: Clean Baseline Evaluation (EXP_001)."""
    model.eval()
    correct = 0
    total = 0
    all_confs = []
    all_margins = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _, _ = model.forward_with_features(x, store_raw=False, compute_state_features=False)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.shape[0])

            input_feats = model.get_input_features(x, logits)
            all_confs.extend(input_feats["clean_top1_confidence"].cpu().tolist())
            all_margins.extend(input_feats["clean_top1_top2_margin"].cpu().tolist())

    accuracy = float(correct / total) if total > 0 else 0.0
    return {
        "experiment_id": "EXP_001_CLEAN_BASELINE",
        "total_samples": total,
        "clean_accuracy": accuracy,
        "mean_top1_confidence": float(np.mean(all_confs)),
        "mean_top1_top2_margin": float(np.mean(all_margins)),
    }


def run_fault_profiling(
    model: HookedResNet18,
    loader: DataLoader,
    injector: FaultInjector,
    injections_per_sample: int,
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stage 2: Fault Injection Profiling and Feature Assembly (EXP_002)."""
    model.eval()
    record_builder = FeatureRecordBuilder()
    static_feats = model.get_static_features()

    total_injections = 0
    harm_by_bit_type = {BitType.SIGN.value: 0, BitType.EXPONENT.value: 0, BitType.MANTISSA.value: 0}
    count_by_bit_type = {BitType.SIGN.value: 0, BitType.EXPONENT.value: 0, BitType.MANTISSA.value: 0}
    harm_by_layer = {l: 0 for l in model.TARGET_LAYERS}
    count_by_layer = {l: 0 for l in model.TARGET_LAYERS}

    global_sample_id = 0

    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            B = x_batch.shape[0]

            # 1. Clean forward pass capturing features and raw activation tensors
            clean_logits, state_feats, raw_acts = model.forward_with_features(
                x_batch, store_raw=True, compute_state_features=True
            )
            input_feats = model.get_input_features(x_batch, clean_logits)

            # 2. Controlled fault injection per sample across layers
            for b_idx in range(B):
                sample_id = global_sample_id + b_idx

                for _ in range(injections_per_sample):
                    # Random layer selection
                    target_layer = injector.rng.choice(model.TARGET_LAYERS)
                    act_tensor = raw_acts[target_layer]

                    # Sample fault coordinate (stratified across sign, exponent, mantissa)
                    coord = injector.sample_fault(
                        target_layer, act_tensor.shape, strategy="stratified"
                    )
                    # Align sample_idx to current batch element
                    coord = FaultCoordinate(
                        layer_name=coord.layer_name,
                        sample_idx=b_idx,
                        channel=coord.channel,
                        height=coord.height,
                        width=coord.width,
                        bit_pos=coord.bit_pos,
                        bit_type=coord.bit_type,
                    )

                    # In-place bit flip on a clone of the batch activation
                    corrupted_act, _, _ = injector.inject(act_tensor, coord, in_place=False)

                    # Propagate corrupted activation downstream to logits
                    corrupted_logits = model.forward_downstream(target_layer, corrupted_act)

                    # Compute mathematical outcome metrics
                    outcome = compute_fault_outcomes(
                        clean_logits[b_idx:b_idx+1],
                        corrupted_logits[b_idx:b_idx+1],
                    )

                    # Record observation
                    layer_state = {k: v[b_idx:b_idx+1] for k, v in state_feats[target_layer].items()}
                    sample_input = {k: v[b_idx:b_idx+1] for k, v in input_feats.items()}

                    record_builder.add_record(
                        sample_id=sample_id,
                        layer_name=target_layer,
                        static_feats=static_feats[target_layer],
                        input_feats=sample_input,
                        state_feats=layer_state,
                        fault_coord=coord,
                        outcome=outcome,
                        batch_idx=0,
                    )

                    # Update profiling statistics
                    is_harm = bool(outcome.is_harmful[0].item())
                    b_type = coord.bit_type.value
                    count_by_bit_type[b_type] += 1
                    if is_harm:
                        harm_by_bit_type[b_type] += 1

                    count_by_layer[target_layer] += 1
                    if is_harm:
                        harm_by_layer[target_layer] += 1

                    total_injections += 1

            global_sample_id += B
            model.clear_activations()

    df = record_builder.to_dataframe()

    harm_rates_by_bit = {
        k: float(harm_by_bit_type[k] / count_by_bit_type[k]) if count_by_bit_type[k] > 0 else 0.0
        for k in count_by_bit_type
    }
    harm_rates_by_layer = {
        k: float(harm_by_layer[k] / count_by_layer[k]) if count_by_layer[k] > 0 else 0.0
        for k in count_by_layer
    }

    profiling_summary = {
        "experiment_id": "EXP_002_FAULT_INJECTION_PROFILING",
        "total_injections": total_injections,
        "overall_harm_rate": float(df["is_harmful"].mean()),
        "harm_rate_by_bit_type": harm_rates_by_bit,
        "harm_rate_by_layer": harm_rates_by_layer,
        "non_finite_rate": float(df["is_non_finite"].mean()),
        "prediction_flip_rate": float(df["prediction_changed"].mean()),
    }

    return df, profiling_summary


def plot_pareto_curves(pareto_df: pd.DataFrame, output_path: str) -> None:
    """Generates a publication-quality Pareto curve: Verification Cost vs Residual Harm."""
    plt.figure(figsize=(8, 5))
    policies = pareto_df["policy_name"].unique()
    markers = {"uniform_random": "o", "static_layer_priority": "s", "input_margin_priority": "^", "static_plus_input": "d", "state_conditioned_proposed": "*"}
    colors = {"uniform_random": "#7f7f7f", "static_layer_priority": "#1f77b4", "input_margin_priority": "#ff7f0e", "static_plus_input": "#2ca02c", "state_conditioned_proposed": "#d62728"}

    for p in policies:
        sub = pareto_df[pareto_df["policy_name"] == p].sort_values("test_residual_harm")
        plt.plot(
            sub["test_residual_harm"],
            sub["test_verification_cost"],
            marker=markers.get(p, "o"),
            color=colors.get(p, None),
            label=p,
            linewidth=2 if "state_conditioned" in p else 1.5,
        )

    plt.xlabel("Empirical Residual Harm $R(\pi)$", fontsize=12)
    plt.ylabel("Verification Cost $V(\pi)$ (Fraction Verified)", fontsize=12)
    plt.title("Verification Cost vs. Residual Harm Pareto Frontier", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run complete verification scheduling experiment.")
    parser.add_argument("--num-samples", type=int, default=500, help="Number of test samples.")
    parser.add_argument("--injections-per-sample", type=int, default=4, help="Fault injections per sample.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--use-synthetic", action="store_true", help="Use deterministic synthetic CIFAR data.")
    parser.add_argument("--data-dir", type=str, default="./data", help="CIFAR-10 data directory.")
    parser.add_argument("--model-type", type=str, default="logistic_regression", help="Estimator model type.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default="./artifacts", help="Output directory.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Initializing Experiment Pipeline on Device: {device}")

    summaries_dir = Path(args.output_dir) / "summaries"
    plots_dir = Path(args.output_dir) / "plots"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset & Model
    dataset = get_dataset(
        num_samples=args.num_samples,
        use_synthetic=args.use_synthetic,
        data_dir=args.data_dir,
        seed=args.random_seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = HookedResNet18(num_classes=10, pretrained=True, cifar_stem=True, device=device)
    injector = FaultInjector(seed=args.random_seed)

    # 2. Stage 1: Clean Baseline Evaluation (EXP_001)
    print("[+] Stage 1: Evaluating Clean Inference Baseline (EXP_001)...")
    clean_summary = run_clean_baseline(model, loader, device)
    with open(summaries_dir / "exp_001_clean_baseline.json", "w") as f:
        json.dump(clean_summary, f, indent=2)

    # 3. Stage 2: Fault Injection Profiling (EXP_002)
    print(f"[+] Stage 2: Controlled Fault Injection Profiling (EXP_002, {len(dataset) * args.injections_per_sample} injections)...")
    df, profiling_summary = run_fault_profiling(
        model, loader, injector, args.injections_per_sample, device
    )
    with open(summaries_dir / "exp_002_fault_summary.json", "w") as f:
        json.dump(profiling_summary, f, indent=2)

    # 4. Stage 3: Disjoint Splitting
    print("[+] Stage 3: Partitioning Disjoint Train / Val / Test Splits by Sample ID...")
    train_df, val_df, test_df = split_dataset_disjoint(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=args.random_seed
    )
    print(f"    Train records: {len(train_df)} | Val records: {len(val_df)} | Test records: {len(test_df)}")

    # 5. Stage 4: Consequence Modeling & Incremental Predictive Value (EXP_003)
    print("[+] Stage 4: Training Nested Consequence Models & Hypothesis Testing (EXP_003)...")
    predictive_results = compare_nested_tiers(
        train_df, test_df, model_type=args.model_type, seed=args.random_seed, n_bootstraps=200
    )
    # Convert metrics dataclasses for JSON serialization
    serialized_predictive = {
        "experiment_id": "EXP_003_FEATURE_INCREMENTAL_VALUE",
        "model_type": predictive_results["model_type"],
        "tiers": {
            k: {
                "auroc": v.auroc,
                "auprc": v.auprc,
                "brier_score": v.brier_score,
                "num_samples": v.num_samples,
                "positive_rate": v.positive_rate,
            }
            for k, v in predictive_results["tiers"].items()
        },
        "incremental_comparison": predictive_results["incremental_comparison"],
    }
    with open(summaries_dir / "exp_003_predictive_value.json", "w") as f:
        json.dump(serialized_predictive, f, indent=2)

    # Generate predicted risk scores for validation and test splits
    from src.consequence_model import FEATURE_TIERS
    m_base = ConsequenceEstimator(model_type=args.model_type, random_state=args.random_seed)
    m_base.fit(train_df[FEATURE_TIERS["static_plus_input"]], train_df["is_harmful"].to_numpy().astype(int))
    val_df = val_df.copy()
    test_df = test_df.copy()
    val_df["risk_static_input"] = m_base.predict_proba(val_df[FEATURE_TIERS["static_plus_input"]])
    test_df["risk_static_input"] = m_base.predict_proba(test_df[FEATURE_TIERS["static_plus_input"]])

    m_state = ConsequenceEstimator(model_type=args.model_type, random_state=args.random_seed)
    m_state.fit(train_df[FEATURE_TIERS["static_plus_input_plus_state"]], train_df["is_harmful"].to_numpy().astype(int))
    val_df["risk_state"] = m_state.predict_proba(val_df[FEATURE_TIERS["static_plus_input_plus_state"]])
    test_df["risk_state"] = m_state.predict_proba(test_df[FEATURE_TIERS["static_plus_input_plus_state"]])

    # 6. Stage 5: Verification Policy Scheduling & Pareto Evaluation (EXP_004)
    print("[+] Stage 5: Evaluating Verification Policies & Residual-Harm Constraints (EXP_004)...")
    budgets = [0.01, 0.05, 0.10, 0.15, 0.20]
    pareto_df = evaluate_pareto_frontier(
        val_df=val_df,
        test_df=test_df,
        risk_col_static_input="risk_static_input",
        risk_col_state="risk_state",
        target_budgets=budgets,
        seed=args.random_seed,
    )
    savings_df = summarize_policy_cost_savings(
        pareto_df, baseline_policy="static_plus_input", target_policy="state_conditioned_proposed"
    )

    pareto_summary = {
        "experiment_id": "EXP_004_POLICY_VERIFICATION_BUDGET",
        "pareto_records": pareto_df.to_dict(orient="records"),
        "cost_savings": savings_df.to_dict(orient="records"),
    }
    with open(summaries_dir / "exp_004_pareto_results.json", "w") as f:
        json.dump(pareto_summary, f, indent=2)

    # 7. Pareto Plot Generation
    plot_path = plots_dir / "exp_004_pareto_curve.png"
    plot_pareto_curves(pareto_df, str(plot_path))
    print(f"[+] Saved Pareto Curve Plot to: {plot_path}")

    # 8. Overall Executive Summary
    overall_summary = {
        "project": "Execution-State-Conditioned Verification Scheduling for Neural Network Memory",
        "clean_baseline": clean_summary,
        "fault_profiling": profiling_summary,
        "hypothesis_1_incremental_predictive_value": serialized_predictive["incremental_comparison"],
        "hypothesis_2_policy_cost_savings": savings_df.to_dict(orient="records"),
    }
    with open(summaries_dir / "overall_executive_summary.json", "w") as f:
        json.dump(overall_summary, f, indent=2)

    print("[+] End-to-End Pipeline Execution Successfully Completed!")


if __name__ == "__main__":
    main()
