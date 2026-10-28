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
- **Date:** 2026-10-28
- **Objective:** Establish baseline clean inference on genuine photographic CIFAR-10 with pre-trained ResNet-18; verify execution-state tensor hook extraction.
- **Config:** Seed 42, 500 genuine photographic CIFAR-10 samples from `data/cifar10_test.parquet`, pre-trained weights `models/resnet18_cifar10.pth`.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4`
- **Artifacts:** [`artifacts/summaries/exp_001_clean_baseline.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_001_clean_baseline.json)
- **Results:** Total samples: 500, Clean accuracy: **$94.60\%$** (473/500), Mean top-1 confidence: $0.9828$, Mean top-1/top-2 margin: $0.9694$.

### `EXP_002_FAULT_INJECTION_PROFILING`
- **Status:** `Completed`
- **Date:** 2026-10-28
- **Objective:** Controlled FP32 bit-flip injection across ResNet-18 activation layers (`layer1` to `layer4`) on genuine CIFAR-10 images. Measure empirical distribution of logit disturbances, label flips, and non-finite outputs across sign, exponent, and mantissa bits.
- **Config:** 2,000 total injections across 500 samples (4 injections/sample), stratified sampling across sign (31), exponent (23–30), and mantissa (0–22).
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4`
- **Artifacts:** [`artifacts/summaries/exp_002_fault_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_002_fault_summary.json)
- **Results:**
  - Total injections: $2,000$.
  - Overall harm rate: $1.95\%$ ($39/2,000$).
  - Harm by bit type: Exponent = **$5.76\%$** ($39/677$), Sign = $0.0\%$ ($0/664$), Mantissa = $0.0\%$ ($0/659$). Exponent flips accounted for 100% of all harmful faults.
  - Harm by layer: `layer1` = $3.55\%$, `layer2` = $1.02\%$, `layer3` = $0.78\%$, `layer4` = $2.44\%$.
  - Non-finite rate: $0.05\%$, Prediction label flip rate: $1.60\%$.

### `EXP_003_FEATURE_INCREMENTAL_VALUE`
- **Status:** `Completed`
- **Date:** 2026-10-28
- **Objective:** Train nested consequence estimators with non-leaked pre-fault static features and evaluate $\Delta\text{AUROC}$ and $\Delta\text{AUPRC}$.
- **Config:** Class-weighted Logistic Regression, Disjoint sample split (Train=1,400, Val=300, Test=300), 200 bootstrap resamples. Static tier uses non-leaked compile-time attributes.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4`
- **Artifacts:** [`artifacts/summaries/exp_003_predictive_value.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_003_predictive_value.json)
- **Results:**
  - Model A (Static - Non-Leaked): $\text{AUROC} = 0.7897$, $\text{AUPRC} = 0.0846$, $\text{Brier} = 0.2317$.
  - Model B (Static+Input): $\text{AUROC} = 0.6681$, $\text{AUPRC} = 0.0864$, $\text{Brier} = 0.2208$.
  - Model C (Static+Input+State): $\text{AUROC} = 0.6457$, $\text{AUPRC} = 0.0660$, $\text{Brier} = 0.2135$.
  - Input over Static: $\Delta\text{AUROC} = -0.1216$, 95% CI: $[-0.2357, -0.0084]$, $p = 0.990$.
  - State over Static+Input: $\Delta\text{AUROC} = -0.0224$, 95% CI: $[-0.0901, +0.0531]$, $p = 0.750$.
  - Note: Non-leaked static features eliminate artificial ~0.99 AUROC inflation. Global ranking null hypothesis cannot be rejected on held-out test split.

### `EXP_004_POLICY_VERIFICATION_BUDGET`
- **Status:** `Completed`
- **Date:** 2026-10-28
- **Objective:** Evaluate verification cost curves under empirical residual harm constraints $\gamma \in [0.01, 0.20]$ with conservative validation calibration ($0.80 \times \gamma$) and exact counts.
- **Config:** Validation-calibrated thresholds evaluated on held-out test split (300 records, 10 harmful events).
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4`
- **Artifacts:** [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json), [`artifacts/plots/exp_004_pareto_curve.png`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png)
- **Results:**
  - Target $\gamma \le 0.20$: Proposed policy achieves **$20.00\%$ test residual harm** ($2/10$ harm, $95\%$ Wilson CI: $[0.0567, 0.5098]$) with **$61.67\%$ verification cost** ($185/300$ verified) — **STRICTLY SATISFIED (Zero Violations)**.
  - Baseline Static+Input achieves $10.00\%$ harm ($1/10$ harm) with $71.67\%$ verification cost ($215/300$ verified) — Satisfied.
  - Uniform Random achieves $20.00\%$ harm ($2/10$ harm) with $77.67\%$ verification cost ($233/300$ verified) — Satisfied.
  - Valid Same-Constraint Comparison: Proposed policy saves **$10.00$ percentage points in verification budget ($13.95\%$ relative reduction)** compared to baseline.
  - Matching Residual Harm Comparison ($R = 20.00\%$): Proposed policy saves **$16.00$ percentage points ($20.6\%$ relative reduction)** compared to Uniform Random.
