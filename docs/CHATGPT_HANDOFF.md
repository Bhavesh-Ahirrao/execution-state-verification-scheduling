# ChatGPT Research Advisor Handoff

**Session/Task:** Task 4 — Budget-Constrained Verification Policy & Evaluation Frontier  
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
  - The entire core codebase is implemented and verified:
    - `src/model.py`: `HookedResNet18` with CIFAR-10 stem and `forward_downstream()` support.
    - `src/fault_injection.py`: Hardware-accurate IEEE 754 single-precision bit flipping in-place.
    - `src/outcome_metrics.py`: Mathematical outcome metrics ($D_\infty$, $D_{\text{rel}}$, label change, non-finite checks, composite harm $Y$).
    - `src/feature_extraction.py`: Tabular assembler and disjoint dataset splitting based on unique `sample_id`.
    - `src/consequence_model.py`: Nested estimator pipelines (Logistic Regression and HistGradientBoosting), evaluation metrics (AUROC, AUPRC, Brier score), and bootstrap confidence intervals / empirical p-values for $\Delta\text{AUROC}$.
    - `src/policy_evaluation.py`: 5 verification policies (Uniform Random, Static Layer, Input Margin, Static+Input Risk Threshold, State-Conditioned Risk Threshold), validation threshold calibration, and Pareto frontier evaluation.
    - `src/statistical_analysis.py`: Statistical aggregation and cost reduction analysis ($\Delta V = V_{\text{baseline}} - V_{\text{proposed}}$).
  - 31 automated unit tests passing 100% via `pytest` in 21.66s on NVIDIA GeForce RTX 3050 Laptop GPU.
- **What Does Not:** Nothing broken. All active tests pass.
- **What Remains Incomplete:** Execution of the end-to-end experimental profiling run on real CIFAR-10 images to generate publication-grade empirical artifacts and plots.

---

## 3. Task Completed
- Built `src/policy_evaluation.py` implementing `compute_residual_harm()`, `compute_verification_cost()`, all 5 verification policies, threshold calibration on validation data, and `evaluate_pareto_frontier()`.
- Built `src/statistical_analysis.py` implementing summary and cost reduction reporting functions.
- Created `tests/test_policy_constraints.py` containing 6 comprehensive unit tests covering mathematical boundaries, policy calibrations, Pareto frontier sweeps, and cost reduction calculations.
- Executed full test suite (`pytest tests/ -v`) confirming 31/31 tests pass.

---

## 4. Implementation Details
- **Verification Policy Hierarchy:**
  1. `UniformRandomPolicy`: Verifies candidates with random probability $p = 1 - \gamma$.
  2. `StaticLayerPolicy`: Greedily verifies layers ordered by offline historical layer vulnerability until validation residual harm $\le \gamma$.
  3. `InputMarginPolicy`: Verifies samples whose clean top-1/top-2 margin is $\le \tau_{\text{margin}}$.
  4. `RiskScoreThresholdPolicy("static_plus_input")`: Calibrates decision threshold on risk predicted by Model B ($\Phi_{\text{static}} \cup \Phi_{\text{input}}$).
  5. `RiskScoreThresholdPolicy("state_conditioned_proposed")`: Calibrates decision threshold on risk predicted by Model C ($\Phi_{\text{static}} \cup \Phi_{\text{input}} \cup \Phi_{\text{state}}$).
- **Threshold Calibration Protocol:**
  For model-based policies, candidate faults in the validation split are sorted in descending order of predicted risk. The maximum threshold $\tau^*$ satisfying $R_{\text{val}}(\tau^*) \le \gamma$ is identified and frozen, then evaluated on the held-out test split.
- **Cost Reduction Evaluation:**
  $\Delta V(\gamma) = V_{\text{static+input}}(\gamma) - V_{\text{state}}(\gamma)$ measures the empirical verification budget saved while maintaining equivalent residual harm $R \le \gamma$.

---

## 5. Scientific Rationale
- **Unbiased Policy Evaluation:** Calibrating decision thresholds on the validation set rather than the test set ensures that test residual harm $R_{\text{test}}$ and verification cost $V_{\text{test}}$ reflect genuine generalization rather than post-hoc threshold tuning.
- **Multi-Baseline Rigor:** Comparing the proposed state-conditioned policy against four distinct baselines (Uniform, Static, Input Margin, Static+Input) isolates whether any observed efficiency gain is truly attributable to execution-state features or merely to static layer depth or input confidence.

---

## 6. Experimental Evidence
- **Commands Executed:**
  ```powershell
  python -m pytest tests/ -v
  ```
- **Test Output Summary:**
  ```
  tests/test_policy_constraints.py::test_residual_harm_and_cost_calculation PASSED [ 83%]
  tests/test_policy_constraints.py::test_uniform_random_policy PASSED      [ 87%]
  tests/test_policy_constraints.py::test_static_layer_policy PASSED        [ 90%]
  tests/test_policy_constraints.py::test_input_margin_policy PASSED        [ 93%]
  tests/test_policy_constraints.py::test_risk_score_threshold_policy PASSED [ 96%]
  tests/test_policy_constraints.py::test_evaluate_pareto_frontier_and_savings PASSED [100%]
  tests/test_consequence_model.py (6 tests) PASSED
  tests/test_fault_injection.py (6 tests) PASSED
  tests/test_model.py (8 tests) PASSED
  tests/test_outcomes.py (5 tests) PASSED
  ============================= 31 passed in 21.66s =============================
  ```

---

## 7. Validation Status
- **Tested & Passed:** 
  - Complete software pipeline (31 unit tests passing).
  - Threshold calibration satisfying empirical residual harm targets.
  - Verification cost and Pareto frontier generation across all 5 policies.
- **Untested / Next:** End-to-end execution on real CIFAR-10 data.

---

## 8. Known Bugs & Limitations
- Full execution across all 10,000 CIFAR-10 test images with thousands of fault injections requires batch profiling orchestration; staged for Task 5.

---

## 9. Decisions Made
1. **Validation-Only Calibration:** Thresholds calibrated strictly on validation data to prevent optimistic test bias.
2. **Five Comparative Policies:** Uniform, Static, Input Margin, Static+Input, and State-Conditioned evaluated under identical budgets.

---

## 10. Research Implications
The verification scheduling framework is mathematically verified and ready to directly test Hypothesis 2 ($H_{1,\text{policy}}$: whether execution-state conditioning achieves lower verification cost $V$ under fixed empirical residual-harm constraint $\gamma$).

---

## 11. Reproducibility Instructions
To reproduce the full test suite:
```powershell
cd c:\Users\Bhavesh\OneDrive\Desktop\final_year
python -m pytest tests/ -v
```

---

## 12. Next Task & Acceptance Criteria
- **Task 5: End-to-End Experiment Execution Pipeline on CIFAR-10**
  - **Dependencies:** Task 4 completed (All core modules and unit tests verified).
  - **Deliverables:**
    1. `experiments/run_experiment.py`: Orchestrates clean inference baseline on CIFAR-10, controlled FP32 bit-flip fault profiling across ResNet-18 layers, feature extraction, consequence model training, and Pareto policy evaluation.
    2. Serialization of machine-readable artifacts:
       - `artifacts/summaries/exp_001_clean_baseline.json`
       - `artifacts/summaries/exp_002_fault_summary.json`
       - `artifacts/summaries/exp_003_predictive_value.json`
       - `artifacts/summaries/exp_004_pareto_results.json`
    3. Automated test script verifying artifact schema and non-emptiness.
  - **Acceptance Criteria:**
    - Experiment runs start-to-finish without errors on GPU.
    - All output artifacts are generated as valid JSON / CSV with machine-readable metrics.
    - All 31 unit tests remain passing.

---

## 13. Questions for ChatGPT Research Advisor
1. **Sample Budget for Profiling:** For the initial reproducible profiling run on the local RTX 3050 GPU, would you recommend evaluating $N = 500$ CIFAR-10 test images with 4 injections per image ($M = 2,000$ ground-truth points), or scaling up to $N = 2,000$ images ($M = 8,000$ points)?
2. **Checkpoint Selection:** Should the CIFAR-10 ResNet-18 weights be loaded from a standard public pre-trained checkpoint (e.g., PyTorch Hub / Torchvision adapted), or should we train a fresh clean model for 10 epochs?
