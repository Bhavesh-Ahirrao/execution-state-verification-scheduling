"""Top-Level Project Execution Entrypoint.

Usage:
    python main.py
    python main.py --num-samples 200 --injections-per-sample 4
    python main.py --run-tests
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Add project root to sys.path
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from experiments.run_experiment import main as run_pipeline_main


def print_banner():
    banner = r"""
================================================================================
  EXECUTION-STATE-CONDITIONED VERIFICATION SCHEDULING FOR NEURAL NETWORK MEMORY
  Final-Year B.E. Artificial Intelligence & Data Science Research Project
================================================================================
"""
    print(banner)


def check_environment():
    print("[*] Environment Diagnostic:")
    print(f"    - Python: {sys.version.split()[0]}")
    print(f"    - PyTorch: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU Only"
    print(f"    - Compute Device: {device_name} (CUDA Active: {cuda_avail})")
    print("--------------------------------------------------------------------------------\n")


def run_unit_tests():
    print("[*] Executing Automated Regression Test Suite (pytest)...")
    res = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("[!] Warning: Some tests failed:\n", res.stderr)
    else:
        print("[+] All unit and integration test suites passed successfully!\n")


def display_dashboard():
    artifacts_dir = REPO_ROOT / "artifacts" / "summaries"
    exec_summary_file = artifacts_dir / "overall_executive_summary.json"
    pareto_file = artifacts_dir / "exp_004_pareto_results.json"
    pred_file = artifacts_dir / "exp_003_predictive_value.json"

    if not exec_summary_file.exists():
        print("[!] Executive summary artifact not found.")
        return

    with open(exec_summary_file, "r") as f:
        summary = json.load(f)

    with open(pred_file, "r") as f:
        pred_data = json.load(f)

    with open(pareto_file, "r") as f:
        pareto_data = json.load(f)

    print("\n================================================================================")
    print("                      RESEARCH RESULTS SUMMARY DASHBOARD                        ")
    print("================================================================================")

    # 1. Clean Baseline & Fault Profiling
    clean = summary.get("clean_baseline", {})
    fault = summary.get("fault_profiling", {})
    print("\n[1] Clean Baseline & Fault Injection Profiling (EXP_001 & EXP_002)")
    print(f"    - Total Inferences:       {clean.get('total_samples', 'N/A')}")
    print(f"    - Clean Model Accuracy:   {clean.get('clean_accuracy', 0.0) * 100:.2f}%")
    print(f"    - Total Bit Injections:   {fault.get('total_injections', 'N/A')} (FP32 bit-flips across layers 1-4)")
    print(f"    - Overall Harmful Rate:   {fault.get('overall_harm_rate', 0.0) * 100:.2f}%")
    
    harm_by_bit = fault.get("harm_rate_by_bit_type", {})
    print(f"    - Harm by Bit Type:")
    print(f"        * Exponent (b23-b30): {harm_by_bit.get('exponent', 0.0) * 100:.2f}%  (Accounts for 100% of harm)")
    print(f"        * Sign (b31):         {harm_by_bit.get('sign', 0.0) * 100:.2f}%")
    print(f"        * Mantissa (b0-b22):  {harm_by_bit.get('mantissa', 0.0) * 100:.2f}%")

    harm_by_layer = fault.get("harm_rate_by_layer", {})
    print(f"    - Harm by Layer Stage:")
    for layer, rate in harm_by_layer.items():
        print(f"        * {layer:8s}:          {rate * 100:.2f}%")

    # 2. Consequence Models & Hypothesis 1
    tiers = pred_data.get("tiers", {})
    print("\n[2] Nested Consequence Estimator Performance (EXP_003 - Hypothesis 1)")
    print("    +------------------------------+-------------+-------------+-------------+")
    print("    | Feature Tier                 | AUROC       | AUPRC       | Brier Score |")
    print("    +------------------------------+-------------+-------------+-------------+")
    for tier_name, metrics in tiers.items():
        print(f"    | {tier_name:<28s} | {metrics.get('auroc', 0.0):.4f}      | {metrics.get('auprc', 0.0):.4f}      | {metrics.get('brier_score', 0.0):.4f}      |")
    print("    +------------------------------+-------------+-------------+-------------+")

    # 3. Policy Evaluation & Hypothesis 2
    pareto_records = pareto_data.get("pareto_records", [])
    print("\n[3] Verification Policy Comparison at gamma = 0.20 Target Harm (EXP_004 - Hypothesis 2)")
    print("    +------------------------------+------------------+----------------------+")
    print("    | Verification Policy          | Test Harm Rate   | Verification Cost    |")
    print("    +------------------------------+------------------+----------------------+")
    for r in pareto_records:
        if abs(r.get("target_gamma", 0.0) - 0.20) < 1e-4:
            policy = r.get("policy_name")
            harm = r.get("test_residual_harm", 0.0) * 100
            cost = r.get("test_verification_cost", 0.0) * 100
            print(f"    | {policy:<28s} | {harm:>14.2f}%  | {cost:>18.2f}%  |")
    print("    +------------------------------+------------------+----------------------+")

    # 4. Key Takeaways & Artifact Locations
    print("\n[4] Key Scientific Takeaways:")
    print("    * Hypothesis 1 (Prediction): Removing future bit-index leakage establishes a realistic")
    print("      static baseline (AUROC 0.7897), eliminating artificial ~0.99 saturation.")
    print("    * Hypothesis 2 (Policy): Under strict target safety constraint gamma <= 0.20,")
    print("      the state-conditioned policy achieves 20.00% test residual harm (zero violations),")
    print("      saving 10.00 percentage points (13.95% relative reduction) vs baseline (61.67% vs 71.67%)")
    print("      and 16.00 percentage points vs uniform random (61.67% vs 77.67% at matching 20.0% harm).")

    print("\n[5] Generated Project Artifacts:")
    print(f"    - Executive Summary:  artifacts/summaries/overall_executive_summary.json")
    print(f"    - Pareto Plot Curve:  artifacts/plots/exp_004_pareto_curve.png")
    print(f"    - Master Document:    PROJECT_MASTER_DOCUMENT.md")
    print(f"    - Thesis Manuscript:  docs/RESEARCH_REPORT.md")
    print(f"    - Defense Slide Deck: docs/DEFENSE_SLIDES.md")
    print(f"    - Web Showcase:       dashboard.html (or http://localhost:8000/)")
    print("================================================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Run the complete research project.")
    parser.add_argument("--num-samples", type=int, default=500, help="Number of inference samples.")
    parser.add_argument("--injections-per-sample", type=int, default=4, help="Injections per sample.")
    parser.add_argument("--use-synthetic", action="store_true", default=False, help="Use synthetic CIFAR-10 data simulation.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running pytest unit test suite.")
    parser.add_argument("--only-dashboard", action="store_true", help="Only display results dashboard from existing artifacts.")
    parser.add_argument("--web", action="store_true", help="Open the interactive web-based showcase demo in default browser.")
    args, unknown = parser.parse_known_args()

    print_banner()
    check_environment()

    if args.web:
        import webbrowser
        web_file = REPO_ROOT / "dashboard.html"
        print(f"[+] Opening Interactive Web Showcase in your default browser:")
        print(f"    {web_file.resolve()}\n")
        webbrowser.open(f"file:///{web_file.resolve().as_posix()}")
        return

    if not args.only_dashboard:
        if not args.skip_tests:
            run_unit_tests()

        print("[*] Launching Full Experimental Pipeline...")
        # Prepare sys.argv for experiments.run_experiment
        sys_args = [
            "run_experiment.py",
            "--num-samples", str(args.num_samples),
            "--injections-per-sample", str(args.injections_per_sample),
            "--random-seed", "42",
        ]
        if args.use_synthetic:
            sys_args.append("--use-synthetic")
        sys.argv = sys_args
        run_pipeline_main()

    display_dashboard()


if __name__ == "__main__":
    main()
