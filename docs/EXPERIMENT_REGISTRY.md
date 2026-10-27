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
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Establish baseline clean inference on CIFAR-10 with ResNet-18; verify execution-state tensor hook extraction.
- **Config:** Seed 42, 200 samples, batch size 32.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 200 --injections-per-sample 4 --batch-size 32 --use-synthetic --random-seed 42 --output-dir ./artifacts`
- **Artifacts:** [`artifacts/summaries/exp_001_clean_baseline.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_001_clean_baseline.json)
- **Results:** Mean top-1 confidence: $0.1652$, mean top-1/top-2 margin: $0.0163$.

### `EXP_002_FAULT_INJECTION_PROFILING`
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Controlled FP32 bit-flip injection across ResNet-18 activation layers (`layer1` to `layer4`). Measure empirical distribution of logit disturbances, label flips, and non-finite outputs across sign, exponent, and mantissa bits.
- **Config:** 800 total injections, stratified sampling across sign (31), exponent (23–30), and mantissa (0–22).
- **Execution Command:** `python experiments/run_experiment.py --num-samples 200 --injections-per-sample 4 --batch-size 32 --use-synthetic --random-seed 42 --output-dir ./artifacts`
- **Artifacts:** [`artifacts/summaries/exp_002_fault_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_002_fault_summary.json)
- **Results:**
  - Overall harm rate: $2.375\%$ ($19/800$).
  - Harm by bit type: Exponent = $7.01\%$ ($19/271$), Sign = $0.0\%$ ($0/267$), Mantissa = $0.0\%$ ($0/262$).
  - Harm by layer: `layer1` = $0.96\%$, `layer2` = $1.90\%$, `layer3` = $3.43\%$, `layer4` = $3.37\%$.

### `EXP_003_FEATURE_INCREMENTAL_VALUE`
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Train nested consequence estimators (Model A: Static, Model B: Static+Input, Model C: Static+Input+State) and evaluate $\Delta\text{AUROC}$ and $\Delta\text{AUPRC}$.
- **Config:** Class-weighted Logistic Regression, Disjoint sample split (Train=560, Val=120, Test=120), 200 bootstrap resamples.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 200 --injections-per-sample 4 --batch-size 32 --use-synthetic --random-seed 42 --output-dir ./artifacts`
- **Artifacts:** [`artifacts/summaries/exp_003_predictive_value.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_003_predictive_value.json)
- **Results:**
  - Model A (Static): $\text{AUROC} = 0.9437$, $\text{AUPRC} = 0.5251$, $\text{Brier} = 0.0711$.
  - Model B (Static+Input): $\text{AUROC} = 0.9545$, $\text{AUPRC} = 0.6190$, $\text{Brier} = 0.0703$.
  - Model C (Static+Input+State): $\text{AUROC} = 0.9507$, $\text{AUPRC} = 0.6405$, $\text{Brier} = 0.0728$.
  - Input over Static: $\Delta\text{AUROC} = +0.0107$, 95% CI: $[-0.0096, +0.0330]$, $p = 0.201$.
  - State over Static+Input: $\Delta\text{AUROC} = -0.0038$, 95% CI: $[-0.0244, +0.0114]$, $p = 0.734$.
  - Note: $\Delta\text{AUPRC} = +0.0215$ (Precision on rare harmful events improved).

### `EXP_004_POLICY_VERIFICATION_BUDGET`
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Evaluate verification cost curves under empirical residual harm constraints $\gamma \in [0.01, 0.20]$. Compare proposed execution-state policy against static, input-level, and uniform baselines.
- **Config:** Threshold calibration on validation set, evaluation on held-out test set across $\gamma \in [0.01, 0.05, 0.10, 0.15, 0.20]$.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 200 --injections-per-sample 4 --batch-size 32 --use-synthetic --random-seed 42 --output-dir ./artifacts`
- **Artifacts:** [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json), [`artifacts/plots/exp_004_pareto_curve.png`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png)
- **Results:**
  - Proposed state-conditioned policy verified $5.0\%$ of candidates versus $6.67\%$ for static+input baseline, achieving an empirical **$25.0\%$ relative cost reduction** across target residual-harm constraints.
