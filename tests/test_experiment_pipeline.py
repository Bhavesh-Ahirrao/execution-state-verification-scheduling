"""Automated Integration Test for End-to-End Experiment Execution Pipeline."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
import pytest


def test_end_to_end_pipeline_execution():
    """Verifies that run_experiment.py executes start-to-finish and outputs valid artifacts."""
    test_out_dir = Path("./artifacts_test")
    if test_out_dir.exists():
        shutil.rmtree(test_out_dir)

    cmd = [
        sys.executable,
        "experiments/run_experiment.py",
        "--num-samples", "20",
        "--injections-per-sample", "2",
        "--batch-size", "10",
        "--use-synthetic",
        "--random-seed", "42",
        "--output-dir", str(test_out_dir),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Pipeline execution failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    # Verify JSON summaries
    summaries_dir = test_out_dir / "summaries"
    expected_files = [
        "exp_001_clean_baseline.json",
        "exp_002_fault_summary.json",
        "exp_003_predictive_value.json",
        "exp_004_pareto_results.json",
        "overall_executive_summary.json",
    ]

    for fname in expected_files:
        fpath = summaries_dir / fname
        assert fpath.exists(), f"Missing artifact: {fname}"
        with open(fpath, "r") as f:
            data = json.load(f)
            assert data is not None
            assert len(data) > 0

    # Verify Pareto plot
    plot_file = test_out_dir / "plots" / "exp_004_pareto_curve.png"
    assert plot_file.exists(), "Pareto curve plot was not generated!"
    assert plot_file.stat().st_size > 0

    # Clean up test artifacts directory
    shutil.rmtree(test_out_dir)
