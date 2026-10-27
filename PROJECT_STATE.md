# Project State

**Last Updated:** 2026-10-27  
**Current Phase:** Phase 1 — Foundation Model & Execution-State Hooks Established  
**Provisional Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*

---

## 1. Executive Summary
The foundational experimental runtime has been established and stabilized. The environment dependency conflict (NumPy 2.x ABI failure with SciPy and Scikit-Learn) was resolved by installing `numpy==1.26.4` alongside `pytest==9.1.1`. 

The core model module `src/model.py` (`HookedResNet18`) has been implemented and verified via automated testing. It successfully executes clean forward passes on CIFAR-10, captures intermediate activations across all four residual stages (`layer1` to `layer4`), and extracts static, input-level, and clean execution-state features without memory leaks or logit disturbance. All 8 automated unit tests in `tests/test_model.py` passed with 100% success rate on the active NVIDIA GeForce RTX 3050 Laptop GPU.

---

## 2. Component Status

| Component | Status | Verification Status | Notes |
| :--- | :--- | :--- | :--- |
| **Workspace & Repo Structure** | Implemented | Verified | Git repo initialized; standard directory layout created. |
| **Governance & Documentation** | Implemented | Verified | All required docs created (Handoff, Context, Logs, Registry, Decisions). |
| **Baseline Config Schema** | Implemented | Verified | `configs/baseline.yaml` created with full parameters. |
| **Python Environment** | Stabilized | Verified | `numpy==1.26.4`, `scipy==1.11.4`, `scikit-learn==1.7.1`, `torch==2.11.0+cu128`, `pytest==9.1.1`. |
| **Model Loader & Hooks (`model.py`)** | Implemented | Verified (8/8 Tests Passed) | `HookedResNet18` with CIFAR-10 stem and activation feature extractors. |
| **Unit Test Suite (`tests/test_model.py`)** | Implemented | Verified | 8 automated unit tests passing in 14.52s. |
| **Fault Injection Engine (`fault_injection.py`)** | Proposed | Staged for Task 2 | Bit-level IEEE 754 FP32 fault injector. |
| **Outcome Metric Library (`outcome_metrics.py`)**| Proposed | Staged for Task 2 | L1/L2/L-inf logit disturbances, label flips, NaN/Inf checks. |
| **Feature Extraction Pipeline (`feature_extraction.py`)** | Proposed | Staged for Task 3 | Dataset-level extraction for training consequence models. |
| **Consequence Estimators (`consequence_model.py`)** | Proposed | Staged for Task 3 | Nested models to test incremental predictive value. |
| **Policy Evaluation (`policy_evaluation.py`)** | Proposed | Staged for Task 4 | Cost vs. empirical residual harm Pareto curve generator. |

---

## 3. What Currently Works
- Environment imports for PyTorch, torchvision, SciPy, Scikit-Learn, PyYAML, and Pytest verified with zero ABI warnings.
- `HookedResNet18` instantiates cleanly on GPU/CPU with CIFAR-10 input dimensions ($32 \times 32 \times 3$).
- Clean intermediate activations are captured at `layer1` ($64 \times 32 \times 32$), `layer2` ($128 \times 16 \times 16$), `layer3` ($256 \times 8 \times 8$), and `layer4` ($512 \times 4 \times 4$).
- Clean execution-state features (L2 norm, variance, sparsity ratio, max abs, saturation ratio) compute without NaNs.
- Input features (confidence, margin, entropy, input norm) and static features (layer depth, param count, element count, weight Frobenius norm) compute as specified.
- Clean logits are bitwise invariant with hooks active vs inactive.
- Memory cleanup via `clear_activations()` tested and verified.

---

## 4. What Is Incomplete
- Software-based bit-level fault injection engine (`src/fault_injection.py`).
- Formal ground-truth outcome metrics (`src/outcome_metrics.py`).
- Automated tests for fault injection and outcome metrics (`tests/test_fault_injection.py`, `tests/test_outcomes.py`).
- Full CIFAR-10 data loader with train/val/test disjoint splitting.

---

## 5. What Is Broken / Current Risks
- **No Active Blockers:** The NumPy ABI incompatibility has been completely resolved.
- **Identified Research Risks:**
  - Need to verify that the FP32 bit-flip injector handles PyTorch CUDA tensor memory layouts seamlessly without creating unnecessary CPU synchronization bottlenecks.

---

## 6. Verified vs. Unverified Status
- **Verified:** 8 unit tests in `tests/test_model.py` executed and passed on RTX 3050 GPU. All environment dependencies verified via automated test script.
- **Unverified:** Any historical numerical findings from prior project discussions.

---

## 7. Current Blockers
- None. Ready for immediate implementation of Task 2.

---

## 8. Exact Next Recommended Task
- **Task 2: Bit-Level Fault Injection Engine & Outcome Metrics Suite**
  - Implement `src/fault_injection.py`: IEEE 754 single-precision bit flipping using in-place integer views (`view(torch.int32)` and `torch.bitwise_xor`).
  - Implement `src/outcome_metrics.py`: Mathematical outcome metrics ($D_\infty$, $D_{\text{rel}}$, top-1 label flip, non-finite check, composite harm).
  - Implement `tests/test_fault_injection.py` and `tests/test_outcomes.py`.
