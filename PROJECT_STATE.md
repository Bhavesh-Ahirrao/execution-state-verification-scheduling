# Project State

**Last Updated:** 2026-10-27  
**Current Phase:** Phase 2 — Bit-Level Fault Injector & Outcome Metrics Library Implemented  
**Provisional Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*

---

## 1. Executive Summary
The experimental pipeline foundation is now fully established with 19/19 passing automated unit tests.
- `src/fault_injection.py` provides hardware-accurate, in-place IEEE 754 single-precision floating-point bit flips (`torch.bitwise_xor` on integer views) supporting sign, exponent, and mantissa bits on CPU and CUDA.
- `src/outcome_metrics.py` implements standardized mathematical divergence metrics ($D_\infty$, $D_{\text{rel}}$, top-1 label change, non-finite checks, and composite harm $Y$).
- `src/model.py` was enhanced with `forward_downstream()` allowing mathematically exact downstream propagation from intermediate layers without redundant upstream recomputation.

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
| **Unit Test Suite (`tests/`)** | Implemented | Verified (19/19 Passed) | Automated suite executing in 12.49s on RTX 3050 GPU. |
| **Feature Extraction (`feature_extraction.py`)** | Proposed | Staged for Task 3 | Structured feature matrix assembler ($\Phi_{\text{static}}, \Phi_{\text{input}}, \Phi_{\text{state}}$). |
| **Consequence Estimators (`consequence_model.py`)** | Proposed | Staged for Task 3 | Nested models to test incremental predictive value. |
| **Policy Evaluation (`policy_evaluation.py`)** | Proposed | Staged for Task 4 | Cost vs. empirical residual harm Pareto curve generator. |

---

## 3. What Currently Works
- In-place bit flipping on GPU/CPU float32 tensors with zero data transfer.
- Verified exact numerical mutations: sign flip ($+1.0 \to -1.0$), exponent flip ($1.0 \to +\infty$), mantissa flip ($1.0 \to 1.5$).
- Downstream forward execution (`forward_downstream`) verified bitwise identical to full forward passes.
- Full outcome metric suite verified with division-by-zero protection ($\epsilon = 10^{-7}$) and non-finite detection.
- All 19 unit tests passing deterministically via `pytest`.

---

## 4. What Is Incomplete
- Feature dataset builder (`src/feature_extraction.py`) to serialize tabular feature matrices for ML training.
- Consequence estimators (`src/consequence_model.py`) and hypothesis test harnesses.
- Budget-constrained verification policy evaluation (`src/policy_evaluation.py`).

---

## 5. What Is Broken / Current Risks
- **No Active Bugs:** All 19 tests pass.
- **Identified Research Risks:**
  - Need to verify CIFAR-10 pre-trained checkpoint availability or train a lightweight clean baseline to ensure clean accuracy is high before collecting ground-truth fault consequence data.

---

## 6. Verified vs. Unverified Status
- **Verified:** 19 automated unit tests across `test_model.py`, `test_fault_injection.py`, and `test_outcomes.py`.
- **Unverified:** Any historical numerical findings from prior project discussions.

---

## 7. Current Blockers
- None.

---

## 8. Exact Next Recommended Task
- **Task 3: Feature Extraction Pipeline & Consequence Estimators**
  - Implement `src/feature_extraction.py`: Tabular dataset builder packaging static, input-level, and clean execution-state features with ground-truth fault outcomes.
  - Implement `src/consequence_model.py`: Estimators for predicting fault consequence under nested feature sets ($M_{\text{static}}$, $M_{\text{static+input}}$, $M_{\text{static+input+state}}$).
  - Implement `tests/test_consequence_model.py`.
