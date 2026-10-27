# Project State

**Last Updated:** 2026-10-27  
**Current Phase:** Phase 3 — Feature Extraction Pipeline & Consequence Estimators Implemented  
**Provisional Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*

---

## 1. Executive Summary
The machine learning pipeline for evaluating conditional fault consequence is now implemented and verified with 25/25 passing automated unit tests across the repository.
- `src/feature_extraction.py` provides `FeatureRecordBuilder` and `split_dataset_disjoint()`, enabling conversion of clean forward passes and offline fault injections into structured tabular datasets with guaranteed 0% input-identity overlap between train, validation, and test splits.
- `src/consequence_model.py` provides `ConsequenceEstimator` with scikit-learn preprocessing pipelines, class-weighted Logistic Regression and HistGradientBoostingClassifier, evaluation metrics (AUROC, AUPRC, Brier score), and bootstrap confidence intervals / p-values for $\Delta\text{AUROC}$.
- Full nested model evaluation comparing Model A (Static), Model B (Static + Input), and Model C (Static + Input + Execution-State) is fully automated and verified via unit tests.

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
| **Unit Test Suite (`tests/`)** | Implemented | Verified (25/25 Passed) | Automated suite executing in 25.79s on RTX 3050 GPU. |
| **Policy Evaluation (`policy_evaluation.py`)** | Proposed | Staged for Task 4 | Cost vs. empirical residual harm Pareto curve generator. |

---

## 3. What Currently Works
- Tabular feature extraction pairing static architecture features, clean input-level features, clean execution-state statistics, and ground-truth fault outcomes.
- Disjoint partitioning guaranteeing zero sample identity leakage across train, val, and test splits.
- Estimators for both linear (Logistic Regression) and non-linear (HistGradientBoosting) consequence prediction.
- Automated hypothesis testing for incremental predictive value ($\Delta\text{AUROC}$) using 95% bootstrap confidence intervals and empirical p-values.
- All 25 unit tests passing deterministically via `pytest`.

---

## 4. What Is Incomplete
- Budget-constrained verification policy evaluation (`src/policy_evaluation.py`).
- Automated tests for policy budget constraints (`tests/test_policy_constraints.py`).
- CIFAR-10 clean inference benchmark and real ground-truth fault profiling execution (`experiments/run_profiling.py`).

---

## 5. What Is Broken / Current Risks
- **No Active Bugs:** All 25 tests pass.
- **Identified Research Risks:**
  - Need to verify that the empirical positive rate for composite harm $Y$ under real CIFAR-10 data is sufficient to avoid degenerate ROC curves (addressed via stratified bit sampling and class-weight balancing).

---

## 6. Verified vs. Unverified Status
- **Verified:** 25 automated unit tests across `test_model.py`, `test_fault_injection.py`, `test_outcomes.py`, and `test_consequence_model.py`.
- **Unverified:** Any historical numerical findings from prior project discussions.

---

## 7. Current Blockers
- None. Ready for Task 4.

---

## 8. Exact Next Recommended Task
- **Task 4: Budget-Constrained Verification Policy & Evaluation Frontier**
  - Implement `src/policy_evaluation.py`: Verification scheduling algorithms under fixed empirical residual-harm constraints $\gamma \in [0.01, 0.20]$.
  - Implement baselines: Uniform Random, Static Vulnerability, Input Vulnerability, Static+Input Combined, and Proposed Execution-State-Conditioned policy.
  - Implement `tests/test_policy_constraints.py`: Unit tests verifying that policies strictly adhere to residual-harm constraints and compute Pareto cost curves.
