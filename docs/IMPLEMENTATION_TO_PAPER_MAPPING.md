# Implementation-to-Paper Mapping

**Project:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*  
**Document:** Traceability Mapping from Source Code & Artifacts to Research Paper Sections  
**Date:** October 2026  

---

## 1. Overview & Purpose

This document provides a line-level, artifact-level traceability mapping connecting every standard section of an academic research paper to the exact source code modules, configuration parameters, unit tests, experimental pipelines, and serialized JSON/plot artifacts in the repository.

Authors drafting manuscripts from this repository should cite the exact modules and artifacts listed below to ensure complete scientific reproducibility.

---

## 2. Research Paper Section Mapping Matrix

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               PAPER-TO-CODE TRACEABILITY MAP                           │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

| Paper Section | Topic & Content Required | Implemented Source Code | Configuration Parameters | Unit / Integration Tests | Serialized Artifacts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Title & Abstract** | - Working title<br>- Core problem: SRAM/DRAM SEUs<br>- 94.60% clean CIFAR-10 baseline<br>- Exponent vulnerability dominance<br>- Non-leaked AUROC: 0.7897<br>- 61.67% verification cost at $\gamma = 0.20$ ($20.00\%$ harm) | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py)<br>[`src/policy_evaluation.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/policy_evaluation.py) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L2-L7) | [`tests/test_experiment_pipeline.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_experiment_pipeline.py) | [`artifacts/summaries/overall_executive_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/overall_executive_summary.json) |
| **1. Introduction** | - Hardware reality: NTV scaling, cosmic rays, SEUs<br>- DMR 100% overhead vs static selective protection<br>- Core research question<br>- Demarcation of prior work vs proposed state conditioning | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L1-L6) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L31-L41) | N/A (Conceptual / Literature) | [`docs/RESEARCH_QUESTION.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/RESEARCH_QUESTION.md)<br>[`docs/PROJECT_CONTEXT.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/PROJECT_CONTEXT.md) |
| **2. Fault Model & In-Place Bit Engine** | - IEEE 754 FP32 representation: sign ($b_{31}$), exponent ($b_{23 \dots 30}$), mantissa ($b_{0 \dots 22}$)<br>- Two's complement bitwise XOR mask representation (`-2147483648` for bit 31)<br>- In-place GPU tensor manipulation without host sync | [`src/fault_injection.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/fault_injection.py#L15-L91) (`BitType`, `inject_single_bit_flip`) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L31-L41) | [`tests/test_fault_injection.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_fault_injection.py#L19-L89) (Sign, exponent, mantissa, spatial isolation) | [`artifacts/summaries/exp_002_fault_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_002_fault_summary.json) |
| **3. Outcome Metrics Library** | - Maximum absolute logit disturbance ($D_\infty$)<br>- Relative output disturbance ($D_{\text{rel}}$ with $\epsilon = 10^{-7}$)<br>- Discrete prediction flip ($\Delta\hat{y}$)<br>- Non-finite detection ($\mathcal{N}_{\text{nonfinite}}$)<br>- Composite harm indicator ($Y$) | [`src/outcome_metrics.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/outcome_metrics.py#L24-L133) (`FaultOutcome`, `compute_fault_outcomes`) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L42-L51) | [`tests/test_outcomes.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_outcomes.py#L19-L99) (D_inf, D_rel, flips, NaNs, composite Y) | [`artifacts/summaries/exp_002_fault_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_002_fault_summary.json) |
| **4. Neural Network Architecture & Hooks** | - ResNet-18 adapted stem ($3 \times 3$ stride 1 conv, `nn.Identity()` maxpool)<br>- Spatial dimension progression: $32 \times 32 \to 16 \times 16 \to 8 \times 8 \to 4 \times 4$<br>- PyTorch forward hooks for activation interception<br>- Forward logit invariance with hooks ($\Delta < 10^{-6}$)<br>- Memory cleanup (`clear_activations()`) | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L15-L103) (`HookedResNet18`) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L13-L18) | [`tests/test_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_model.py#L22-L82), [`tests/test_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_model.py#L158-L167) | [`models/resnet18_cifar10.pth`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/models/resnet18_cifar10.pth) (SHA256: `F6562425...`) |
| **5. Accelerated Downstream Propagation** | - Mathematical exactness of `forward_downstream()`<br>- Downstream stages: skips upstream layers, evaluates intermediate to logits<br>- FLOPs reduction characterization (up to 75% for `layer4`, theoretical average 37.5%)<br>- Logit bitwise invariance ($\Delta = 0.0$) | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L143-L175) (`forward_downstream`) | N/A | Evaluated via [`experiments/run_experiment.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/experiments/run_experiment.py#L193) & verified numerically in audit | Profiling logs in [`experiments/run_experiment.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/experiments/run_experiment.py) |
| **6. Three-Tier Feature Space & Disjoint Splitting** | - Pre-fault static features ($X_{\text{static}}$, 4 features: depth, params, elements, Frobenius norm; zero bit leakage)<br>- Clean input features ($X_{\text{input}}$, 4 features: top-1 confidence, margin, entropy, input norm)<br>- Clean execution-state features ($X_{\text{state}}$, 5 features: L2 norm, variance, sparsity, max abs, saturation)<br>- Post-fault diagnostic tier ($X_{\text{fault}}$)<br>- Zero-leakage disjoint splitting by unique `sample_id` (70% train, 15% val, 15% test) | [`src/feature_extraction.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/feature_extraction.py#L17-L45), [`src/feature_extraction.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/feature_extraction.py#L47-L162) (`FeatureRecordBuilder`, `split_dataset_disjoint`) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L23-L30), [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L52-L69) | [`tests/test_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_model.py#L83-L157), [`tests/test_consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_consequence_model.py#L72-L152) | Feature records in [`experiments/run_experiment.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/experiments/run_experiment.py) |
| **7. Consequence Modeling & Hypothesis 1 Testing** | - Nested models: Model A (Static), Model B (Static+Input), Model C (Proposed State)<br>- Class-weighted Logistic Regression with Standard Scaler<br>- Paired bootstrap hypothesis testing ($B=1,000$)<br>- Metrics: AUROC, AUPRC, Brier Score, $\Delta\text{AUROC}$ 95% CIs, empirical p-values<br>- Failure to reject $\mathcal{H}_{0,\text{pred}}$ ($p = 0.750$) | [`src/consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/consequence_model.py#L54-L261) (`ConsequenceEstimator`, `evaluate_predictions`, `bootstrap_delta_auc`, `compare_nested_tiers`) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L6) (`random_seed: 42`) | [`tests/test_consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_consequence_model.py#L153-L223) | [`artifacts/summaries/exp_003_predictive_value.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_003_predictive_value.json) |
| **8. Policy Scheduling & Pareto Utility (Hypothesis 2)** | - 5 verification scheduling policies:<br>  1. Uniform Random<br>  2. Static Layer Priority<br>  3. Input Margin Priority<br>  4. Static + Input Baseline<br>  5. State-Conditioned Proposed<br>- Conservative validation calibration ($0.80 \times \gamma$)<br>- Empirical residual harm $R(\pi)$ and verification cost $V(\pi)$<br>- Exact counts and Wilson score 95% CIs<br>- Pareto frontier evaluation across budgets $\gamma \in [0.01, 0.20]$ | [`src/policy_evaluation.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/policy_evaluation.py#L31-L311) (`VerificationPolicy`, `evaluate_pareto_frontier`), [`src/statistical_analysis.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/statistical_analysis.py#L38-L87) | [`configs/baseline.yaml`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs/baseline.yaml#L70-L77) | [`tests/test_policy_constraints.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_policy_constraints.py#L57-L163) | [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json), [`artifacts/plots/exp_004_pareto_curve.png`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png) |
| **9. Empirical Results Section** | - EXP_001 Clean Baseline ($94.60\%$ accuracy, $N=500$)<br>- EXP_002 Profiling: Exponent dominance ($100\%$ harm share, $5.76\%$ rate), Layer harm distribution<br>- EXP_003 AUROC results: Model A (0.7897), Model B (0.6681), Model C (0.6457)<br>- EXP_004 Policy results: Cost $61.67\%$, Harm $20.00\%$ at $\gamma = 0.20$<br>- Cost reduction: 10.00 percentage points (13.95% relative) vs baseline, 16.00 percentage points (20.6% relative) vs uniform random | [`experiments/run_experiment.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/experiments/run_experiment.py#L100-L417) | CLI arguments (`--num-samples 500`, `--injections-per-sample 4`) | [`tests/test_experiment_pipeline.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_experiment_pipeline.py) | All JSON files in [`artifacts/summaries/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/) |
| **10. Discussion & Metric Divergence** | - Reconciliation of AUROC failure vs Policy cost savings<br>- Global AUROC integrates over all thresholds across $>98\%$ benign data<br>- Policy operates at calibrated threshold $\tau^* = 0.3838$<br>- Operating point utility of execution state | [`PROJECT_MASTER_DOCUMENT.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/PROJECT_MASTER_DOCUMENT.md#L402-L407) | N/A (Analytical Discussion) | N/A | [`docs/DECISIONS_AND_FAILURES.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/DECISIONS_AND_FAILURES.md#L98-L99) |
| **11. Threats to Validity & Limitations** | - Software tensor simulation vs physical radiation/SEUs<br>- Finite test sample power (10 harmful events in test split)<br>- ResNet-18 residual dampening vs VGG / ViT<br>- Offline simulation vs online hardware overhead | [`PROJECT_MASTER_DOCUMENT.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/PROJECT_MASTER_DOCUMENT.md#L578-L585) | N/A (Methodological Limitations) | N/A | [`docs/RESEARCH_EVIDENCE_AUDIT.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/RESEARCH_EVIDENCE_AUDIT.md), [`docs/UNSUPPORTED_OR_UNVERIFIED_CLAIMS.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/UNSUPPORTED_OR_UNVERIFIED_CLAIMS.md) |

---

## 3. Paper Figure & Table Generation Guide

### Table 1: Model & Dataset Baseline Specifications
- **Data Source:** `artifacts/summaries/exp_001_clean_baseline.json`
- **Fields:** Total samples ($500$), Clean Accuracy ($94.60\%$), Mean Confidence ($0.9828$), Mean Margin ($0.9694$).
- **Supporting Code:** `experiments/run_experiment.py::run_clean_baseline()`

### Table 2: Fault Vulnerability Distribution by Bit Field and Layer Stage
- **Data Source:** `artifacts/summaries/exp_002_fault_summary.json`
- **Fields:**
  - Bit groups: Exponent ($5.76\%$ harm rate, $39/677$), Sign ($0.0\%$, $0/664$), Mantissa ($0.0\%$, $0/659$).
  - Layers: `layer1` ($3.55\%$, $18/507$), `layer2` ($1.02\%$, $5/490$), `layer3` ($0.78\%$, $4/512$), `layer4` ($2.44\%$, $12/491$).
  - Overall Harm Rate: $1.95\%$ ($39/2000$). Non-finite Rate: $0.05\%$ ($1/2000$). Flip Rate: $1.60\%$ ($32/2000$).
- **Supporting Code:** `experiments/run_experiment.py::run_fault_profiling()`

### Table 3: Hypothesis 1 Nested Estimator Discrimination Metrics
- **Data Source:** `artifacts/summaries/exp_003_predictive_value.json`
- **Fields:**
  - Model A (Static): $\text{AUROC} = 0.7897$, $\text{AUPRC} = 0.0846$, $\text{Brier} = 0.2317$.
  - Model B (Static+Input): $\text{AUROC} = 0.6681$, $\text{AUPRC} = 0.0864$, $\text{Brier} = 0.2208$.
  - Model C (Proposed State): $\text{AUROC} = 0.6457$, $\text{AUPRC} = 0.0660$, $\text{Brier} = 0.2135$.
  - Hypothesis Test: $\Delta\text{AUROC} = -0.0224$, $95\%\text{ CI}: [-0.0901, +0.0531]$, $p = 0.750$.
- **Supporting Code:** `src/consequence_model.py::compare_nested_tiers()`

### Table 4: Hypothesis 2 Verification Scheduling Policy Performance ($\gamma = 0.20$)
- **Data Source:** `artifacts/summaries/exp_004_pareto_results.json`
- **Fields:**
  - Proposed State-Conditioned: Harm = $20.00\%$ ($2/10$, $95\%$ Wilson CI: $[5.67\%, 50.98\%]$), Cost = $61.67\%$ ($185/300$), Satisfied = True.
  - Static + Input Baseline: Harm = $10.00\%$ ($1/10$, $95\%$ Wilson CI: $[1.79\%, 40.42\%]$), Cost = $71.67\%$ ($215/300$), Satisfied = True.
  - Uniform Random: Harm = $20.00\%$ ($2/10$, $95\%$ Wilson CI: $[5.67\%, 50.98\%]$), Cost = $77.67\%$ ($233/300$), Satisfied = True.
  - Static Layer Priority: Harm = $10.00\%$ ($1/10$), Cost = $73.33\%$ ($220/300$), Satisfied = True.
  - Input Margin Priority: Harm = $30.00\%$ ($3/10$), Cost = $62.67\%$ ($188/300$), Satisfied = False.
- **Supporting Code:** `src/policy_evaluation.py::evaluate_pareto_frontier()`

### Figure 1: Verification Cost vs. Residual Harm Pareto Frontier
- **Image Artifact:** `artifacts/plots/exp_004_pareto_curve.png`
- **Supporting Code:** `experiments/run_experiment.py::plot_pareto_curves()`
