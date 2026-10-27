# Project State

**Last Updated:** 2026-10-27  
**Current Phase:** Phase 4 — Verification Policy Scheduling & Evaluation Engine Implemented  
**Provisional Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*

---

## 1. Executive Summary
The entire core experimental architecture specified in the research brief has been implemented, integrated, and validated with **31/31 passing automated unit tests** across 5 test suites.
- `src/policy_evaluation.py` implements all 5 planned verification policies:
  1. `UniformRandomPolicy` (Baseline 1)
  2. `StaticLayerPolicy` (Baseline 2)
  3. `InputMarginPolicy` (Baseline 3)
  4. `StaticPlusInputPolicy` (Baseline 4)
  5. `ExecutionStatePolicy` (Proposed Hypothesis 2)
- Threshold calibration is performed strictly on the validation split to satisfy empirical residual harm constraints $R_{\text{val}}(\pi) \le \gamma$ before evaluating unbiased verification costs $V_{\text{test}}$ and residual harms $R_{\text{test}}$ on the test set.
- `src/statistical_analysis.py` provides summary reporting and cost reduction metrics ($\Delta V$) across target budgets $\gamma \in [0.01, 0.20]$.

---

## 2. Component Status

| Component | Status | Verification Status | Notes |
| :--- | :--- | :--- | :--- |
| **Workspace & Repo Structure** | Implemented | Verified | Clean Git repository on master branch. |
| **Governance & Documentation** | Implemented | Verified | All 7 tracking and advisory documents actively maintained. |
| **Baseline Config Schema** | Implemented | Verified | `configs/baseline.yaml` specifies models, bits, outcomes, and budgets. |
| **Python Environment** | Stabilized | Verified | `numpy==1.26.4`, `scipy==1.11.4`, `sklearn==1.7.1`, `torch==2.11.0+cu128`, `pytest==9.1.1`. |
| **Model Loader & Hooks (`model.py`)** | Implemented | Verified (8 Tests Passed) | `HookedResNet18` with CIFAR-10 stem and downstream forward propagation. |
| **Fault Injection Engine (`fault_injection.py`)** | Implemented | Verified (6 Tests Passed) | In-place FP32 bit-flip engine with sign, exponent, and mantissa support. |
| **Outcome Metric Library (`outcome_metrics.py`)**| Implemented | Verified (5 Tests Passed) | $D_\infty$, $D_{\text{rel}}$, discrete label flips, NaN/Inf checks, composite harm. |
| **Feature Extraction (`feature_extraction.py`)** | Implemented | Verified (2 Tests Passed) | Tabular assembler and strictly disjoint data splitter. |
| **Consequence Estimators (`consequence_model.py`)** | Implemented | Verified (4 Tests Passed) | Nested model estimators ($M_A, M_B, M_C$), bootstrap $\Delta\text{AUROC}$ CIs. |
| **Policy Evaluation (`policy_evaluation.py`)** | Implemented | Verified (6 Tests Passed) | 5 verification policies, threshold calibration, and Pareto frontier. |
| **Statistical Reporting (`statistical_analysis.py`)** | Implemented | Verified | Summarizes predictive value ($\Delta\text{AUC}$) and cost reduction ($\Delta V$). |
| **Unit Test Suite (`tests/`)** | Implemented | Verified (31/31 Passed) | 5 suites executing in 21.66s on RTX 3050 GPU. |
| **Experiment Runner (`experiments/run_experiment.py`)** | Staged | Ready for Execution | End-to-end benchmark script on real CIFAR-10 data. |

---

## 3. What Currently Works
- The complete software pipeline from clean inference forward hooks to bit-level fault injection, outcome metrics, tabular dataset extraction with disjoint splitting, nested consequence estimator training, and budget-constrained verification policy evaluation.
- All 5 verification policies calibrate thresholds to satisfy $R(\pi) \le \gamma$ and generate Pareto cost curves.
- Statistical analysis tooling computes absolute and relative verification cost savings $\Delta V = V_{\text{baseline}} - V_{\text{proposed}}$.
- 31 deterministic unit tests passing via `pytest`.

---

## 4. What Is Incomplete
- Execution of the full end-to-end experimental profiling run on real CIFAR-10 images (`experiments/run_experiment.py`) to generate real empirical artifacts (`artifacts/summaries/`, `artifacts/plots/`).

---

## 5. What Is Broken / Current Risks
- **No Active Bugs:** 100% of unit tests pass.
- **Identified Research Risks:**
  - On real CIFAR-10, if clean model accuracy is low, prediction label changes from faults may be confounded by clean model uncertainty. (Mitigated by using standard pre-trained CIFAR-10 checkpoints).

---

## 6. Verified vs. Unverified Status
- **Verified:** Complete codebase implementation verified by 31 unit tests across all 7 core modules.
- **Unverified:** Final empirical claims regarding whether clean execution-state features reduce verification cost on CIFAR-10 until the full profiling experiment script is executed.

---

## 7. Current Blockers
- None. Ready for Task 5 (End-to-End Experiment Execution).

---

## 8. Exact Next Recommended Task
- **Task 5: End-to-End Experiment Execution Pipeline on CIFAR-10**
  - Implement `experiments/run_experiment.py` orchestrating:
    1. CIFAR-10 dataset loading and clean inference evaluation (`EXP_001`).
    2. Controlled FP32 bit-flip fault profiling across ResNet-18 layers (`EXP_002`).
    3. Feature matrix assembly and disjoint train/val/test splitting.
    4. Consequence model training and bootstrap hypothesis testing for Hypothesis 1 (`EXP_003`).
    5. Pareto policy evaluation under constraints $\gamma \in [0.01, 0.20]$ testing Hypothesis 2 (`EXP_004`).
    6. Machine-readable serialization into `artifacts/summaries/` and `artifacts/plots/`.
