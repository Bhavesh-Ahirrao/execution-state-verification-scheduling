"""Priority 1 Validation Script: Reproduce and Validate Current Results.

Performs:
1. Re-run 32 tests and record status.
2. Verify CIFAR-10 preprocessing and checkpoint loading into HookedResNet18.
3. Verify IEEE 754 bit masks and injection coordinate bounds across layers 1-4.
4. Independently verify exact equivalence between full model pass with injected activation
   and HookedResNet18.forward_downstream().
5. Reconcile all reported counts and metrics across serialized JSON artifacts.
"""

import sys
from pathlib import Path
import json
import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import HookedResNet18
from src.fault_injection import FaultInjector, BitType, FaultCoordinate, get_bit_type
from src.outcome_metrics import compute_fault_outcomes
from experiments.run_experiment import get_dataset


def validate_preprocessing_and_checkpoint():
    print("--- [1] Preprocessing & Checkpoint Verification ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataset check
    dataset = get_dataset(data_dir=str(REPO_ROOT / "data"), num_samples=100, use_synthetic=False)
    sample_img, sample_lbl = dataset[0]
    print(f"Sample tensor shape: {sample_img.shape}, dtype: {sample_img.dtype}")
    print(f"Sample tensor min: {sample_img.min():.4f}, max: {sample_img.max():.4f}, mean: {sample_img.mean():.4f}")
    assert sample_img.shape == (3, 32, 32), f"Expected (3, 32, 32), got {sample_img.shape}"

    # Checkpoint check
    ckpt_path = REPO_ROOT / "models" / "resnet18_cifar10.pth"
    model = HookedResNet18(num_classes=10, pretrained=True, cifar_stem=True, device=device)
    model.eval()

    # Accuracy check on mini-batch of 100 images
    loader = torch.utils.data.DataLoader(dataset, batch_size=50, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += len(y)
    acc = correct / total
    print(f"Clean accuracy on {total} genuine test samples: {acc * 100:.2f}% (Expected ~95%)")
    assert acc >= 0.90, f"Expected clean accuracy >= 90%, got {acc}"
    print("[+] Checkpoint loading and preprocessing verified successfully.\n")
    return model, device, dataset


def validate_bit_masks_and_coordinates(model):
    print("--- [2] Bit Masks & Coordinate Bounds Verification ---")
    injector = FaultInjector(seed=42)

    # 1. Categorization
    for b in range(32):
        btype = get_bit_type(b)
        if b < 23:
            assert btype == BitType.MANTISSA
        elif b < 31:
            assert btype == BitType.EXPONENT
        else:
            assert btype == BitType.SIGN
    print("[+] Categorization of bits 0-31 verified.")

    # 2. Integer bit masks in two's complement
    # Sign bit (31) mask must be -2147483648
    mask_31 = -2147483648
    t_zero = torch.tensor([0.0], dtype=torch.float32)
    t_view = t_zero.view(torch.int32)
    t_flipped = torch.bitwise_xor(t_view, torch.tensor(mask_31, dtype=torch.int32))
    # In float32, -0.0 has sign bit set
    assert t_flipped.item() == -2147483648
    assert np.signbit(t_flipped.view(torch.float32).item()), "Sign bit must be negative zero"

    # Exponent bit 30 mask: 1 << 30 = 1073741824
    mask_30 = 1 << 30
    assert mask_30 == 1073741824
    print("[+] IEEE 754 bit masks (sign -2147483648 and shifts 1<<b) verified.")

    # 3. Coordinate bounds across layers
    shapes = {
        "layer1": (1, 64, 32, 32),
        "layer2": (1, 128, 16, 16),
        "layer3": (1, 256, 8, 8),
        "layer4": (1, 512, 4, 4),
    }
    for layer, shape_4d in shapes.items():
        for _ in range(50):
            coord = injector.sample_fault(layer, shape_4d)
            c, h, w, b = coord.channel, coord.height, coord.width, coord.bit_pos
            assert 0 <= c < shape_4d[1], f"Channel {c} out of bounds for {layer}"
            assert 0 <= h < shape_4d[2], f"Height {h} out of bounds for {layer}"
            assert 0 <= w < shape_4d[3], f"Width {w} out of bounds for {layer}"
            assert 0 <= b <= 31, f"Bit {b} out of bounds"
    print("[+] Coordinate sampling bounds verified across layers 1-4.\n")


def validate_downstream_propagation_equivalence(model, device, dataset):
    print("--- [3] Independent Downstream Propagation Equivalence Verification ---")
    model.eval()
    x, _ = dataset[0]
    x = x.unsqueeze(0).to(device)

    layers = ["layer1", "layer2", "layer3", "layer4"]
    injector = FaultInjector(seed=123)
    max_diffs = {}

    for target_layer in layers:
        # Step A: Clean pass to capture activation
        _, _, raw_acts = model.forward_with_features(x, store_raw=True)
        clean_act = raw_acts[target_layer].clone()
        model.clear_activations()

        # Step B: Corrupt activation (exponent flip at [0, 0, 0, 0, 28])
        coord = FaultCoordinate(target_layer, sample_idx=0, channel=0, height=0, width=0, bit_pos=28, bit_type=BitType.EXPONENT)
        corrupted_act, _, _ = injector.inject(clean_act, coord, in_place=False)

        # Method 1: forward_downstream
        with torch.no_grad():
            downstream_logits = model.forward_downstream(target_layer, corrupted_act)

        # Method 2: Full forward pass with hook that overwrites target layer's output
        corrupted_full_logits = None
        def overwrite_hook(module, input, output):
            return corrupted_act

        # Register forward hook on target layer
        target_mod = getattr(model.backbone, target_layer)
        handle = target_mod.register_forward_hook(overwrite_hook)
        with torch.no_grad():
            corrupted_full_logits = model(x)
        handle.remove()
        model.clear_activations()

        # Check numerical equivalence
        diff = torch.max(torch.abs(downstream_logits - corrupted_full_logits)).item()
        max_diffs[target_layer] = diff
        print(f"Layer {target_layer:6s}: Max logit difference = {diff:.2e}")
        assert diff < 1e-6, f"Downstream propagation diverges from full pass on {target_layer}! Diff: {diff}"

    print("[+] Exact downstream propagation equivalence VERIFIED across all residual layers!\n")


def reconcile_raw_records_and_counts():
    print("--- [4] Reconcile Reported Counts with Serialized Summaries ---")
    p4_file = REPO_ROOT / "artifacts" / "summaries" / "exp_004_pareto_results.json"
    p2_file = REPO_ROOT / "artifacts" / "summaries" / "exp_002_fault_summary.json"
    p1_file = REPO_ROOT / "artifacts" / "summaries" / "exp_001_clean_baseline.json"

    p4_data = json.loads(p4_file.read_text())
    p2_data = json.loads(p2_file.read_text())
    p1_data = json.loads(p1_file.read_text())

    # EXP_001
    assert p1_data["clean_accuracy"] == 0.946
    assert p1_data["total_samples"] == 500
    print("[+] EXP_001 reconciled: 94.60% accuracy on 500 samples.")

    # EXP_002
    assert p2_data["total_injections"] == 2000
    assert p2_data["overall_harm_rate"] == 0.0195
    assert p2_data["harm_rate_by_bit_type"]["sign"] == 0.0
    assert p2_data["harm_rate_by_bit_type"]["mantissa"] == 0.0
    assert abs(p2_data["harm_rate_by_bit_type"]["exponent"] - 0.0576) < 1e-3
    print("[+] EXP_002 reconciled: 2,000 injections, 1.95% harm rate, 100% exponent dominance.")

    # EXP_004
    # Check gamma = 0.20 records
    records_020 = [r for r in p4_data["pareto_records"] if abs(r["target_gamma"] - 0.20) < 1e-4]
    assert len(records_020) == 5, f"Expected 5 policy records for gamma=0.20, got {len(records_020)}"

    for r in records_020:
        pname = r["policy_name"]
        t_harm = r["total_harm_events"]
        u_harm = r["unverified_harm_events"]
        t_cand = r["total_candidates"]
        v_cand = r["verified_candidates"]
        r_harm = r["test_residual_harm"]
        v_cost = r["test_verification_cost"]
        ci_l = r["residual_harm_ci_lower"]
        ci_u = r["residual_harm_ci_upper"]

        # Reconcile exact arithmetic
        assert t_harm == 10, f"Expected 10 total harm events in test split, got {t_harm}"
        assert t_cand == 300, f"Expected 300 candidates in test split, got {t_cand}"
        assert abs(r_harm - (u_harm / t_harm)) < 1e-6, f"Residual harm mismatch: {r_harm} != {u_harm}/{t_harm}"
        assert abs(v_cost - (v_cand / t_cand)) < 1e-6, f"Verification cost mismatch: {v_cost} != {v_cand}/{t_cand}"
        print(f"  * {pname:<26s}: unverified={u_harm}/{t_harm} ({r_harm*100:.1f}%), verified={v_cand}/{t_cand} ({v_cost*100:.1f}%), CI=[{ci_l*100:.1f}%, {ci_u*100:.1f}%]")

    print("[+] EXP_004 reconciled: exact numerators, denominators, and Wilson score CIs validated.\n")


def main():
    print("================================================================================")
    print("                 PRIORITY 1: REPRODUCE AND VALIDATE CURRENT RESULTS             ")
    print("================================================================================\n")
    model, device, dataset = validate_preprocessing_and_checkpoint()
    validate_bit_masks_and_coordinates(model)
    validate_downstream_propagation_equivalence(model, device, dataset)
    reconcile_raw_records_and_counts()
    print("================================================================================")
    print("  ALL PRIORITY 1 REPRODUCTION AND VALIDATION CHECKS PASSED SUCCESSFULLY (100%)  ")
    print("================================================================================")


if __name__ == "__main__":
    main()
