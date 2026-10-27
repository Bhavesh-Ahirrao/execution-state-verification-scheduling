# Experiment Registry

This registry serves as the immutable record of all completed, in-progress, and planned experimental executions.

---

## 1. Registry Format & Logging Standard
Every experiment must record:
1. **Experiment ID:** Unique string identifier.
2. **Date:** Execution timestamp.
3. **Research Question / Hypothesis:** Explicit hypothesis being tested.
4. **Configuration:** Random seed, model architecture, dataset split, target layers.
5. **Fault Model:** Bit range, injection rate, tensor targets.
6. **Execution Command:** Exact command string to reproduce the run.
7. **Artifact Paths:** Relative repository paths to raw outputs and serialized metrics.
8. **Results & Uncertainty:** Key quantitative values, 95% confidence intervals, and p-values.
9. **Status:** `Proposed`, `Running`, `Completed`, `Failed`, or `Unverified Historical`.

---

## 2. Historical Context (Experiments 0–5)

| Experiment ID | Historical Purpose | Status | Ground-Truth Notes |
| :--- | :--- | :--- | :--- |
| `EXP_HIST_0_5` | Exploratory runs on fault injection & layer sensitivity | **Unverified Historical Observation** | Notebooks 0–5 and Exp 2B CSV are unavailable in workspace. Numerical claims are treated as unverified until independently rerun. |

---

## 3. Experiment Register

### `EXP_001_CLEAN_BASELINE`
- **Status:** `Ready for Execution` (Harness verified; dataset runner queued)
- **Objective:** Establish baseline clean inference accuracy on CIFAR-10 with ResNet-18; verify execution-state tensor hook extraction without performance or memory leakage.
- **Config:** `configs/baseline.yaml`
- **Dependencies:** `src/model.py` (Complete).
- **Unit Test Verification:** `tests/test_model.py` (8/8 passed).
- **Artifacts:** `artifacts/summaries/exp_001_clean_baseline.json` (Staged).

### `EXP_002_FAULT_INJECTION_PROFILING`
- **Status:** `Ready for Execution`
- **Objective:** Controlled FP32 bit-flip injection across ResNet-18 activation layers (`layer1` to `layer4`). Measure empirical distribution of logit disturbances, label flips, and non-finite outputs across sign, exponent, and mantissa bits.
- **Config:** `configs/baseline.yaml`
- **Dependencies:** `src/fault_injection.py` (Verified), `src/outcome_metrics.py` (Verified).
- **Unit Test Verification:** `tests/test_fault_injection.py` (6/6 passed), `tests/test_outcomes.py` (5/5 passed).
- **Artifacts:** `artifacts/raw/exp_002_fault_data.parquet`, `artifacts/summaries/exp_002_summary.json`

### `EXP_003_FEATURE_INCREMENTAL_VALUE`
- **Status:** `Ready for Execution` (Estimator pipeline and hypothesis tests implemented and verified)
- **Objective:** Train consequence estimators under Static, Static+Input, and Static+Input+State feature sets. Evaluate AUROC, AUPRC, Brier score, and bootstrap test on $\Delta \text{AUROC}$.
- **Config:** `configs/baseline.yaml`
- **Dependencies:** `src/feature_extraction.py` (Verified), `src/consequence_model.py` (Verified).
- **Unit Test Verification:** `tests/test_consequence_model.py` (6/6 passed).
- **Artifacts:** `artifacts/summaries/exp_003_feature_value.json`

### `EXP_004_POLICY_VERIFICATION_BUDGET`
- **Status:** `Ready for Execution` (All 5 policies, calibration, and Pareto frontier implemented and verified)
- **Objective:** Evaluate verification cost curves under empirical residual harm constraints $\gamma \in [0.01, 0.20]$. Compare proposed execution-state policy against static, input-level, and uniform baselines.
- **Config:** `configs/baseline.yaml`
- **Dependencies:** `src/policy_evaluation.py` (Verified), `src/statistical_analysis.py` (Verified).
- **Unit Test Verification:** `tests/test_policy_constraints.py` (6/6 passed).
- **Artifacts:** `artifacts/summaries/exp_004_policy_results.json`, `artifacts/plots/exp_004_pareto_curves.png`
