# Project State

**Last Updated:** 2026-10-27  
**Current Phase:** Phase 0 — Workspace Initialization & Governance Setup  
**Provisional Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*

---

## 1. Executive Summary
The workspace has been initialized from a clean slate. Earlier exploratory notebook artifacts (Experiments 0–5), experimental CSVs, and synopsis PDFs are confirmed **missing/unavailable** in this local workspace. In accordance with project integrity requirements, all historical observations are classified as **unverified historical observations**. Zero code or raw data has been fabricated.

The project structure, governance framework, configuration schema, and research specifications are now established. No experimental source code has been implemented yet, pending research-advisor alignment on the proposed minimal experiment sequence.

---

## 2. Component Status

| Component | Status | Verification Status | Notes |
| :--- | :--- | :--- | :--- |
| **Workspace & Repo Structure** | Implemented | Verified | Git repo initialized; standard directory layout created. |
| **Governance & Documentation** | Implemented | Verified | All required docs created (Handoff, Context, Logs, Registry, Decisions). |
| **Baseline Config Schema** | Implemented | Verified | `configs/baseline.yaml` created with full parameters. |
| **Python Environment** | Partially Verified | Identified Risk | Python 3.10.11 + PyTorch 2.11 (CUDA active on RTX 3050). NumPy 2.x breaks SciPy/sklearn. |
| **Model Loader & Hooks (`model.py`)** | Proposed | Not Implemented | ResNet-18 clean forward hooks to capture intermediate activations. |
| **Fault Injection Engine (`fault_injection.py`)** | Proposed | Not Implemented | Bit-level IEEE 754 FP32 fault injector. |
| **Outcome Metric Library (`outcome_metrics.py`)**| Proposed | Not Implemented | L1/L2/L-inf logit disturbances, label flips, NaN/Inf checks. |
| **Feature Extraction (`feature_extraction.py`)** | Proposed | Not Implemented | Static, input-level, clean execution-state feature extraction. |
| **Consequence Estimator (`consequence_model.py`)** | Proposed | Not Implemented | Predictive models (logistic regression, gradient boosted trees). |
| **Policy Evaluation (`policy_evaluation.py`)** | Proposed | Not Implemented | Cost vs. empirical residual harm Pareto curve generator. |
| **Unit Test Suite (`tests/`)** | Proposed | Not Implemented | Deterministic testing for fault injection, metrics, and budget constraints. |

---

## 3. What Currently Works
- Clean workspace initialized with Git version control.
- Formal documentation structure fully populated and interlinked.
- Hardware environment surveyed: NVIDIA GeForce RTX 3050 Laptop GPU confirmed operational with PyTorch CUDA runtime.
- Baseline configuration file defined (`configs/baseline.yaml`).

---
## 4. What Is Incomplete
- Implementation of experimental source code (`src/`).
- Automated test suite (`tests/`).
- Benchmark dataset ingestion (CIFAR-10 clean test subset).
- Baseline execution scripts (`experiments/`).

---
## 5. What Is Broken / Current Risks
- **NumPy 2.x vs SciPy / Scikit-Learn ABI Incompatibility:** The global Python environment has `numpy==2.2.6` installed while `scipy==1.11.4` and `scikit-learn==1.7.1` require `numpy<2`. Importing `scipy.sparse` or `sklearn` fails with `AttributeError: _ARRAY_API not found` and `ImportError: numpy.core.multiarray failed to import`.
  - *Remediation:* Create an isolated virtual environment (`.venv`) with pinned `numpy==1.26.4`, or downgrade numpy in the user environment before implementing estimators.

---
## 6. Verified vs. Unverified Status
- **Verified:** Local GPU presence, PyTorch 2.11.0+cu128 availability, empty state of legacy workspace, git directory structure.
- **Unverified:** Any quantitative claims regarding fault sensitivity, bit-flip distribution impacts, or execution-state predictive margins mentioned in past project conversations. All must be reproduced de novo.

---
## 7. Current Blockers
- **Plan Approval:** Implementation of the first engineering task (`src/model.py` and `tests/test_outcomes.py`) is awaiting user and research-advisor review of the proposed experiment sequence.
- **Environment Remediation:** NumPy downgrade required before scikit-learn models can be trained or evaluated.

---
## 8. Exact Next Recommended Task
- **Task 1: Environment Stabilization & Foundation Tests.**
  - Resolve the NumPy/SciPy dependency conflict.
  - Implement a clean PyTorch ResNet-18 forward pass on CIFAR-10 with execution-state activation extraction hooks.
  - Write unit tests verifying that forward activation dimensions and clean logit outputs match expectations.
