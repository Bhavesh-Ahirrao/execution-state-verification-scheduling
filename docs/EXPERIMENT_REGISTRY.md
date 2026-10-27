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
- **Config:** Seed 42, 500 samples, batch size 64.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4 --use-synthetic`
- **Artifacts:** [`artifacts/summaries/exp_001_clean_baseline.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_001_clean_baseline.json)
- **Results:** Total samples: 500, Clean accuracy: $11.4\%$, Mean top-1 confidence: $0.2533$, Mean top-1/top-2 margin: $0.1201$.

### `EXP_002_FAULT_INJECTION_PROFILING`
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Controlled FP32 bit-flip injection across ResNet-18 activation layers (`layer1` to `layer4`). Measure empirical distribution of logit disturbances, label flips, and non-finite outputs across sign, exponent, and mantissa bits.
- **Config:** 2,000 total injections across 500 samples (4 injections/sample), stratified sampling across sign (31), exponent (23–30), and mantissa (0–22).
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4 --use-synthetic`
- **Artifacts:** [`artifacts/summaries/exp_002_fault_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_002_fault_summary.json)
- **Results:**
  - Total injections: $2,000$.
  - Overall harm rate: $2.90\%$ ($58/2,000$).
  - Harm by bit type: Exponent = $8.57\%$ ($58/677$), Sign = $0.0\%$ ($0/664$), Mantissa = $0.0\%$ ($0/659$). Exponent flips accounted for 100% of all harmful faults.
  - Harm by layer: `layer1` = $2.56\%$, `layer2` = $1.63\%$, `layer3` = $3.13\%$, `layer4` = $4.28\%$.
  - Non-finite rate: $0.65\%$, Prediction label flip rate: $1.25\%$.

### `EXP_003_FEATURE_INCREMENTAL_VALUE`
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Train nested consequence estimators (Model A: Static, Model B: Static+Input, Model C: Static+Input+State) and evaluate $\Delta\text{AUROC}$ and $\Delta\text{AUPRC}$.
- **Config:** Class-weighted Logistic Regression, Disjoint sample split (Train=1,400, Val=300, Test=300), 200 bootstrap resamples.
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4 --use-synthetic`
- **Artifacts:** [`artifacts/summaries/exp_003_predictive_value.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_003_predictive_value.json)
- **Results:**
  - Model A (Static): $\text{AUROC} = 0.9898$, $\text{AUPRC} = 0.7681$, $\text{Brier} = 0.0834$.
  - Model B (Static+Input): $\text{AUROC} = 0.9843$, $\text{AUPRC} = 0.7314$, $\text{Brier} = 0.0827$.
  - Model C (Static+Input+State): $\text{AUROC} = 0.9744$, $\text{AUPRC} = 0.6383$, $\text{Brier} = 0.0827$.
  - Input over Static: $\Delta\text{AUROC} = -0.0055$, 95% CI: $[-0.0212, +0.0066]$, $p = 0.840$.
  - State over Static+Input: $\Delta\text{AUROC} = -0.0099$, 95% CI: $[-0.0223, -0.0011]$, $p = 0.985$.
  - Note: In this high-AUROC regime, static features dominate global ranking discrimination ($\text{AUROC} \approx 0.99$), leaving minimal uncaptured variance for linear classification.

### `EXP_004_POLICY_VERIFICATION_BUDGET`
- **Status:** `Completed`
- **Date:** 2026-10-27
- **Objective:** Evaluate verification cost curves under empirical residual harm constraints $\gamma \in [0.01, 0.20]$. Compare proposed execution-state policy against static, input-level, and uniform baselines.
- **Config:** Validation-calibrated thresholds $\tau^* = \max \{\tau : R_{\text{val}}(\tau) \le \gamma\}$ evaluated on held-out test split (300 records).
- **Execution Command:** `python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4 --use-synthetic`
- **Artifacts:** [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json), [`artifacts/plots/exp_004_pareto_curve.png`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png)
- **Results:**
  - Proposed state-conditioned policy achieves lower residual harm ($23.08\%$) compared to static+input baseline ($61.54\%$) at modest cost ($8.33\%$ vs. $2.33\%$).
  - Uniform random requires $90.3\% \dots 99.7\%$ verification cost to eliminate harm.
  - Static layer priority verifies $49.33\%$ with $30.77\%$ residual harm.
  - Input margin priority verifies $78.67\%$ with $38.46\%$ residual harm.
  - State-conditioned policy provides a superior Pareto trade-off compared to heuristic layer and margin policies.
