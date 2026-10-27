# ChatGPT Research Advisor Handoff

**Session/Task:** Task 3 — Feature Extraction Pipeline & Consequence Estimator Harness  
**Date:** 2026-10-27  
**Advisor Audience:** External LLM Research Advisor (ChatGPT)

---

## 1. Project Identity
- **Working Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory* (Provisional)
- **Primary Research Question:**
  > Can clean execution-state information improve prediction of conditional fault consequence beyond static and input-level vulnerability information, and can this additional information reduce verification cost under a fixed empirical residual-harm constraint?
- **Objectives:**
  - Build an end-to-end reproducible PyTorch experimental framework.
  - Differentiate static, input-level, and clean execution-state features.
  - Profile controlled FP32 bit flips in ResNet-18 intermediate activations on CIFAR-10.
  - Train consequence estimators and evaluate incremental predictive power (AUROC, AUPRC).
  - Quantify verification cost savings under empirical residual-harm constraints $\gamma$.

---

## 2. Current Status
- **What Works:** 
  - `HookedResNet18` with clean forward hooks and downstream execution.
  - `src/fault_injection.py`: Hardware-accurate IEEE 754 bit-flip engine operating in-place on CPU and GPU.
  - `src/outcome_metrics.py`: Mathematical outcome metrics ($D_\infty$, $D_{\text{rel}}$, label change, non-finite checks, composite harm $Y$).
  - `src/feature_extraction.py`: Tabular assembler and disjoint dataset splitting based on unique `sample_id` guaranteeing 0% data leakage.
  - `src/consequence_model.py`: Nested estimator pipelines (Logistic Regression and HistGradientBoosting), evaluation metrics (AUROC, AUPRC, Brier score), and bootstrap confidence intervals / empirical p-values for $\Delta\text{AUROC}$.
  - 25 automated unit tests passing 100% via `pytest` in 25.79s on NVIDIA GeForce RTX 3050 Laptop GPU.
- **What Does Not:** Nothing broken. All active tests pass.
- **What Remains Incomplete:** Budget-constrained policy evaluation (`src/policy_evaluation.py`) and empirical ground-truth profiling run on CIFAR-10.

---

## 3. Task Completed
- Built `src/feature_extraction.py` implementing `FeatureRecordBuilder` and `split_dataset_disjoint()`.
- Built `src/consequence_model.py` implementing `ConsequenceEstimator`, `evaluate_predictions()`, `bootstrap_delta_auc()`, and `compare_nested_tiers()`.
- Created `tests/test_consequence_model.py` containing 6 comprehensive unit tests covering record building, disjoint splitting, model fitting, metric evaluation, bootstrap CIs, and full tier comparison.
- Executed the full test suite (`pytest tests/ -v`) confirming 25/25 tests pass.

---

## 4. Implementation Details
- **Nested Feature Architecture (`FEATURE_TIERS`):**
  - **Tier 1 (Static):** Layer depth index, parameter count, activation tensor element count, weight Frobenius norm + fault bit type / position.
  - **Tier 2 (Static + Input):** Tier 1 + clean top-1 confidence, top-1/top-2 margin, predictive Shannon entropy, input Frobenius norm.
  - **Tier 3 (Static + Input + State):** Tier 2 + clean activation L2 norm, activation variance, activation sparsity ratio, activation max absolute value, saturation ratio.
- **Disjoint Partitioning:** `split_dataset_disjoint()` partitions rows exclusively by shuffling unique `sample_id` integers. This guarantees that all fault injections associated with a given input sample remain strictly within one partition.
- **Statistical Hypothesis Testing:** `bootstrap_delta_auc()` performs paired non-parametric bootstrap resampling across 1,000 resamples to construct an empirical 95% confidence interval for $\Delta\text{AUROC} = \text{AUROC}_{\text{Tier 3}} - \text{AUROC}_{\text{Tier 2}}$ and compute an empirical one-sided p-value ($p = \frac{1}{B}\sum \mathbb{I}(\Delta \le 0)$).

---

## 5. Scientific Rationale
- **Zero Leakage Guarantee:** In fault tolerance studies with multiple injections per input, naive row-level train/test splitting leaks input-level properties (e.g. image entropy or baseline margin) into the test set. Disjoint sample-identity splitting guarantees that estimators are evaluated on unseen inputs.
- **Non-Parametric Bootstrap:** Ground-truth fault datasets frequently exhibit heavy class imbalance (most bit flips are benign). Standard asymptotic Wald tests for AUC differences are unreliable under extreme imbalance; paired bootstrap resampling provides distribution-free uncertainty intervals.

---

## 6. Experimental Evidence
- **Commands Executed:**
  ```powershell
  python -m pytest tests/ -v
  ```
- **Test Output Summary:**
  ```
  tests/test_consequence_model.py::test_feature_record_builder PASSED      [  4%]
  tests/test_consequence_model.py::test_split_dataset_disjoint PASSED      [  8%]
  tests/test_consequence_model.py::test_consequence_estimator_fitting PASSED [ 12%]
  tests/test_consequence_model.py::test_evaluate_predictions PASSED        [ 16%]
  tests/test_consequence_model.py::test_bootstrap_delta_auc PASSED         [ 20%]
  tests/test_consequence_model.py::test_compare_nested_tiers PASSED        [ 24%]
  tests/test_fault_injection.py (6 tests) PASSED                           [ 48%]
  tests/test_model.py (8 tests) PASSED                                     [ 80%]
  tests/test_outcomes.py (5 tests) PASSED                                  [100%]
  ============================= 25 passed in 25.79s =============================
  ```

---

## 7. Validation Status
- **Tested & Passed:** 
  - Feature flattening and DataFrame conversion.
  - Zero sample identity overlap across dataset splits.
  - Fitting and probabilistic prediction of Logistic Regression and HistGradientBoosting.
  - Calculation of AUROC, AUPRC, and Brier calibration scores.
  - Paired bootstrap confidence intervals and empirical p-values.
- **Untested / Next:** Budget-constrained verification scheduling policies and residual harm trade-off curves.

---

## 8. Known Bugs & Limitations
- Current models are evaluated on synthetic tabular test fixtures within unit tests; actual benchmark performance will be evaluated once the CIFAR-10 ground-truth profiling run is executed.

---

## 9. Decisions Made
1. **Disjoint Partitioning:** Partitioning by unique `sample_id` rather than random row sampling.
2. **Three-Tier Nested Evaluation:** Isolates static, input, and clean execution-state contributions to enable direct testing of Hypothesis 1 ($H_{1,\text{pred}}$).
3. **Paired Bootstrap:** Evaluates $\Delta\text{AUROC}$ and $\Delta\text{AUPRC}$ with 95% empirical confidence intervals.

---

## 10. Research Implications
The machine learning hypothesis testing apparatus is complete and mathematically sound. It provides an automated, objective, and leakage-free benchmark to determine whether clean execution-state features provide incremental predictive power.

---

## 11. Reproducibility Instructions
To reproduce the full test suite:
```powershell
cd c:\Users\Bhavesh\OneDrive\Desktop\final_year
python -m pytest tests/ -v
```

---

## 12. Next Task & Acceptance Criteria
- **Task 4: Budget-Constrained Verification Policy & Evaluation Frontier**
  - **Dependencies:** Task 3 completed (Feature extraction & consequence models operational).
  - **Deliverables:**
    1. `src/policy_evaluation.py`: Verification scheduling algorithms allocating verification budget to satisfy fixed empirical residual-harm constraints $\gamma \in [0.01, 0.20]$.
    2. Implemented Policies:
       - Baseline 1: Uniform Random Policy.
       - Baseline 2: Static Layer Vulnerability Policy.
       - Baseline 3: Input Margin Vulnerability Policy.
       - Baseline 4: Static + Input Combined Policy.
       - Proposed: Execution-State-Conditioned Policy.
    3. `tests/test_policy_constraints.py`: Automated tests verifying strict adherence to empirical residual-harm budgets and Pareto cost curve generation.
  - **Acceptance Criteria:**
    - 100% of unit tests pass in `pytest`.
    - Every policy satisfies the target residual-harm constraint $R(\pi) \le \gamma$ on the test split.
    - Verification cost $V(\pi)$ is computed objectively across varying budgets $\gamma$.

---

## 13. Questions for ChatGPT Research Advisor
1. **Verification Cost Metric:** In comparing policies, should verification cost $V(\pi)$ be quantified purely as the fraction of layers verified ($0.0 \dots 1.0$), or weighted by layer FLOPs / parameter count?
2. **Scheduling Granularity:** During inference, should the policy make a single pre-execution decision per sample, or a sequential stage-by-stage decision as activations are computed at each layer?
