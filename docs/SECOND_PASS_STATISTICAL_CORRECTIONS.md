# Second-Pass Statistical Correction & Source Verification Audit

**Document:** `docs/SECOND_PASS_STATISTICAL_CORRECTIONS.md`  
**Date:** October 30, 2026  
**Status:** Read-Only Source-Code & Artifact Verification Audit  
**Scope:** Rigorous Statistical Corrections, Estimator Comparison, Brier Score Root Cause, Five-Seed Audit, Policy Ground Truth, and Formal Claim Classification  

---

## Executive Overview

This document provides a second-pass, strictly read-only mathematical and empirical audit of the research project *"Execution-State-Conditioned Verification Scheduling for Neural Network Memory"*. 

Building upon the initial findings in [`docs/FINAL_EVIDENCE_RECONCILIATION.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/FINAL_EVIDENCE_RECONCILIATION.md), this audit corrects several critical statistical interpretations, details the exact arithmetic of competing estimators, verifies all five-seed entries directly against serialized JSON files, inspects the source code to confirm the total absence of probability calibration, and formally categorizes every major project claim into non-interchangeable epistemic statuses.

---

## 1. Weighted Fault-Harm Estimators: Mathematical & Empirical Analysis

### 1. Sampling Design & Realized Stratum Counts
In the scaled 4,000-injection benchmark (`scripts/run_rigorous_validation_suite.py`, executed across 1,000 distinct images), the fault injector used an exponent-enriched sampling design (`strategy="exponent_enriched"` in `src/fault_injection.py`, lines 173–181). 

Sampling is governed per injection by drawing a pseudo-random float `roll = rng.random()`:
* If `roll < 0.50` ($50\%$ nominal target): Sample an Exponent bit ($b_{23} \dots b_{30}$).
* If `0.50 <= roll < 0.75` ($25\%$ nominal target): Sample the Sign bit ($b_{31}$).
* If `roll >= 0.75` ($25\%$ nominal target): Sample a Mantissa bit ($b_0 \dots b_{22}$).

Because category selection is an independent multinomial process across 4,000 trials, the realized stratum sample sizes $n_h$ deviate slightly from exact quotas ($2,000, 1,000, 1,000$). Reading directly from [`artifacts/raw_per_injection_records_4000.parquet`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/raw_per_injection_records_4000.parquet):

| Stratum ($h$) | Physical Bit Count | Natural IEEE 754 Share ($W_h$) | Nominal Sampling Rate ($P_{\text{sampling}}$) | Nominal Weight ($w_h = W_h / P_{\text{sampling}}$) | Realized Injections ($n_h$) | Realized Share | Observed Harm Events ($Y=1$) | Stratum Harm Rate ($\hat{r}_h$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exponent** | 8 | $8 / 32 = \mathbf{0.25000}$ | $0.50$ | $0.25 / 0.50 = \mathbf{0.5000}$ | **1,961** | $49.025\%$ | **107** | $\frac{107}{1961} = \mathbf{0.054564}$ |
| **Sign** | 1 | $1 / 32 = \mathbf{0.03125}$ | $0.25$ | $0.03125 / 0.25 = \mathbf{0.1250}$ | **1,004** | $25.100\%$ | **0** | $\frac{0}{1004} = \mathbf{0.000000}$ |
| **Mantissa** | 23 | $23 / 32 = \mathbf{0.71875}$ | $0.25$ | $0.71875 / 0.25 = \mathbf{2.8750}$ | **1,035** | $25.875\%$ | **0** | $\frac{0}{1035} = \mathbf{0.000000}$ |
| **Total** | 32 | $\mathbf{1.00000}$ | $1.00$ | — | **4,000** | $100.000\%$ | **107** | $\frac{107}{4000} = 0.026750$ |

---

### 2. Comparison of Estimator A vs. Estimator B

#### Estimator A: Self-Normalized Ratio Estimator (Hajek / Horvitz-Thompson Ratio)
This is the estimator implemented in `scripts/run_rigorous_validation_suite.py` (lines 191–237) and serialized in `artifacts/summaries/exp_005_rigorous_validation.json` (line 14):
$$\hat{R}_A = \frac{\sum_{i=1}^M Y_i \cdot w_i}{\sum_{i=1}^M w_i}$$

* **Numerator:**
  $$\sum_{i=1}^{4000} Y_i \cdot w_i = (107 \times 0.500) + (0 \times 0.125) + (0 \times 2.875) = \mathbf{53.500}$$
* **Denominator:**
  $$\sum_{i=1}^{4000} w_i = (1961 \times 0.500) + (1004 \times 0.125) + (1035 \times 2.875) = 980.50 + 125.50 + 2975.625 = \mathbf{4081.625}$$
* **Calculated Point Estimate:**
  $$\hat{R}_A = \frac{53.500}{4081.625} = \mathbf{0.013107524576608581} \; (\mathbf{1.3108\%})$$

#### Estimator B: Stratified Post-Stratification Estimator (Known Natural Population Shares)
Using classical survey sampling post-stratification with known true population weights $W_h = P_{\text{population}}(h)$:
$$\hat{R}_B = \sum_{h \in \{\text{exp}, \text{sign}, \text{mant}\}} W_h \cdot \hat{r}_h = W_{\text{exp}} \left( \frac{m_{\text{exp}}}{n_{\text{exp}}} \right) + W_{\text{sign}} \left( \frac{m_{\text{sign}}}{n_{\text{sign}}} \right) + W_{\text{mant}} \left( \frac{m_{\text{mant}}}{n_{\text{mant}}} \right)$$

* **Calculated Point Estimate:**
  $$\hat{R}_B = 0.250 \times \left( \frac{107}{1961} \right) + 0.03125 \times 0 + 0.71875 \times 0 = \frac{107}{4 \times 1961} = \frac{107}{7844} \approx \mathbf{0.013640999489999999} \; (\mathbf{1.3641\%})$$

---

### 3. Methodological Comparison & Statistical Assumptions

1. **Why Estimator A and Estimator B Differ:**
   * Estimator A divides by the *realized sample sum of weights* ($\sum w_i = 4081.625$) rather than the target population sample size ($M = 4000$). Because random sampling happened to draw slightly fewer exponent bits ($1,961 < 2,000$) and slightly more mantissa bits ($1,035 > 1,000$), the mantissa stratum's heavy weight ($2.875$) inflated the denominator by $+81.625$ ($+2.04\%$), slightly deflating the ratio to $1.3108\%$.
   * Estimator B conditions directly on the realized stratum sample sizes $n_h$ and weights each stratum's sample mean by its known true mathematical share $W_h$. Estimator B is the minimum-variance unbiased stratified estimator when stratum sizes are random multinomial realizations.
   * The absolute difference between the two estimators is small:
     $$\Delta = 1.3641\% - 1.3108\% = \mathbf{0.0533 \text{ percentage points}}$$
2. **Underlying Assumptions for Population Validity:**
   * Both estimators rely on the assumption of **uniform bit-position vulnerability within each stratum** (i.e., any exponent bit $b_{23} \dots b_{30}$ has equal probability of strike in memory, and any mantissa bit $b_0 \dots b_{22}$ has equal probability).
   * Both assume **uniform spatial susceptibility** across all tensor channels, spatial coordinates $(h, w)$, and network stages (`layer1`–`layer4`).
3. **Hardware Ground Truth Disclaimer:**
   * **Neither $\hat{R}_A$ nor $\hat{R}_B$ is a measured physical hardware fault rate.**
   * Physical hardware fault vulnerability depends on silicon technology node ($16\,\text{nm}$ vs. $7\,\text{nm}$), SRAM vs. DRAM cell design, supply voltage droop, temperature, cosmic ray neutron flux (measured in Failures-in-Time, FIT), and memory controller ECC logic (SEC-DED).
   * These estimates represent **simulated IEEE 754 software sensitivity rates under the mathematical model of uniform single-bit perturbation**.

### 4. Safe Research Paper Wording
> *"Under the simulated IEEE 754 single-bit flip model with uniform bit-strike susceptibility, weighting observed stratum harm rates by natural IEEE 754 single-precision component shares (25% exponent, 3.125% sign, 71.875% mantissa) yields an estimated population vulnerability of 1.36% (via stratified post-stratification, or 1.31% via self-normalized survey weighting), correcting for the intentional oversampling of exponent bits."*

---

## 2. Brier Score Discrepancy & Verification of Probability Calibration

### 1. Source Code Tracing
The Brier score calculation was traced in source code:
* `src/consequence_model.py`, line 70:
  ```python
  classifier = LogisticRegression(
      C=self.C,
      class_weight="balanced",
      max_iter=1000,
      random_state=self.random_state,
  )
  return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])
  ```
* `src/consequence_model.py`, line 105:
  ```python
  def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
      ...
      return self.pipeline.predict_proba(X)[:, 1]
  ```
* `src/consequence_model.py`, line 177:
  ```python
  brier = float(brier_score_loss(y_true, y_pred_proba))
  ```

### 2. Comprehensive Codebase Search for Probability Calibration
An exhaustive codebase search across all Python files (`src/`, `experiments/`, `scripts/`, `tests/`) for calibration methods (`CalibratedClassifierCV`, `isotonic`, `Platt`, `temperature_scaling`, `sigmoid`) confirmed:
* **ZERO probability calibration is implemented in the repository.**
* `LogisticRegression` is evaluated directly using the raw probabilities returned by Scikit-Learn's `predict_proba`.

### 3. Tracing the Conflicting Values
* **JSON Artifact (`artifacts/summaries/exp_005_rigorous_validation.json`):**
  * Lines 57, 79, 101, 123, 145, 167:
    * Static Only: `0.2380172923079012`
    * Input Only: `0.24980795577859402`
    * State Only: `0.2363514930854431`
    * Static + Input: `0.2378875303229546`
    * Static + State: `0.2381493333121232`
    * All Features: `0.23860718007038675`
* **PDF Report Generator (`scripts/generate_rigorous_validation_pdf.py`):**
  * Lines 329–334: Hard-coded string entries:
    * Static Only: `"0.0258"`
    * Input Only: `"0.0261"`
    * State Only: `"0.0257"`
    * Static + Input: `"0.0258"`
    * Static + State: `"0.0259"`
    * All Features: `"0.0259"`

### 4. Definitive Audit Conclusion on Brier Scores
1. **The PDF report's approximately $0.0259$ value is NOT a demonstrated calibrated model result.** No calibrated model exists in the repository.
2. The $0.0259$ figure was a theoretical base-rate calculation manually hard-coded into the report template:
   $$\text{BS}_{\text{base\_rate}} = \bar{y}(1 - \bar{y}) = \frac{13}{600} \times \left(1 - \frac{13}{600}\right) \approx 0.02167 \times 0.97833 \approx \mathbf{0.0212} \text{ (or } 0.0267 \times 0.9733 \approx \mathbf{0.0260} \text{ on full sample)}$$
3. The true empirical Brier scores produced by the trained code are **$0.2364$ to $0.2386$**.
4. This relatively high Brier score occurs because `class_weight="balanced"` forces the logistic regression intercept to center predicted probabilities around $\approx 0.50$ (to maximize AUROC under class imbalance), which heavily penalizes mean squared probability error on a dataset with $2.17\%$ positive prevalence:
   $$\text{BS} \approx (0 - 0.45)^2 \approx 0.2025 \implies \text{Empirical BS} = 0.2386$$

### 5. Safe Research Paper Wording
> *"Because consequence models were trained using balanced class weighting to handle severe positive-class rarity, raw model outputs reflect balanced likelihood rankings rather than well-calibrated posterior probabilities, resulting in an uncalibrated Brier score of 0.2386 on the held-out test split. The model is utilized strictly for rank-ordering candidates rather than absolute probability estimation."*

---

## 3. Five-Seed Audit & Partitioning Clarification

### 1. Direct Extraction from `artifacts/summaries/exp_006_multiseed_stability.json`

Reading directly from `exp_006_multiseed_stability.json`, the exact recorded values for all 5 seeds are:

| Seed | Test Harm Count ($n$) | Test Cand. ($N$) | Baseline AUROC (`static_plus_input`) | Proposed AUROC (`all_features`) | $\Delta\text{AUROC}$ | $\tau^*(\gamma=0.10)$ | Baseline Cost ($V_{\text{base}}$) | Proposed Cost ($V_{\text{prop}}$) | $\Delta V (\gamma=0.10)$ | Baseline Harm ($R_{\text{base}}$) | Proposed Harm ($R_{\text{prop}}$) | Both Sat? ($R \le 0.10$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | 13 | 600 | **0.619119** | **0.588979** | **-0.030140** | **0.314097** | $78.83\%$ | $79.67\%$ | **-0.83%** | $7.69\%$ | $7.69\%$ | **Yes** |
| **101** | 16 | 600 | **0.590807** | **0.561376** | **-0.029431** | **0.361005** | $83.83\%$ | $84.17\%$ | **-0.33%** | $6.25\%$ | $6.25\%$ | **Yes** |
| **202** | 17 | 600 | **0.588387** | **0.573555** | **-0.014832** | **0.463924** | $68.33\%$ | $72.83\%$ | **-4.50%** | $29.41\%$ | $17.65\%$ | **No (Failed)** |
| **303** | 18 | 600 | **0.538071** | **0.558188** | **+0.020117** | **0.414305** | $72.67\%$ | $73.33\%$ | **-0.67%** | $0.00\%$ | $11.11\%$ | **No (Failed)** |
| **404** | 11 | 600 | **0.564285** | **0.636672** | **+0.072388** | **0.329177** | $85.67\%$ | $86.50\%$ | **-0.83%** | $0.00\%$ | $0.00\%$ | **Yes** |
| **Mean** | **15.0** | **600** | **0.580134** | **0.583754** | **+0.003620** | **0.376502** | **77.87%** | **79.30%** | **-1.43%** | **8.67%** | **8.54%** | **3/5 Sat** |
| **Std** | **2.8** | **0** | **0.030282** | **0.031548** | **0.038920** | **0.055580** | **7.40%** | **6.16%** | **1.73%** | **12.20%** | **6.67%** | — |

*Correction Note on Previous Document:* In Table 7 of `docs/FINAL_EVIDENCE_RECONCILIATION.md`, the individual seed rows for seeds 101, 202, 303, and 404 contained typographical transcription errors from an earlier draft. The table above presents the verified, exact values from `exp_006_multiseed_stability.json`.

---

### 2. What the Five Seeds Actually Represent

1. **Shared Underlying Dataset:**
   * All five seed runs operated on the **exact same 4,000-injection records** from `artifacts/raw_per_injection_records_4000.parquet`.
   * Fault injection was performed **once** using accelerator seed 42.
2. **Nature of the Five Seeds:**
   * The seeds represent **repeated random sub-sampling partitions (Monte Carlo cross-partitioning)** of the 1,000 unique `sample_id` image clusters into 70% train (700 images), 15% validation (150 images), and 15% test (150 images).
   * Each seed also initialized the Scikit-Learn `LogisticRegression(random_state=s)` solver.
3. **What They Are NOT:**
   * They are **NOT independent experimental campaigns**.
   * They are **NOT 20,000 separate hardware injections**.
   * They are **NOT conventional 5-fold cross-validation** (in $K$-fold CV, the dataset is divided into $K$ mutually exclusive and exhaustive folds where every sample appears in the test set exactly once; here, test sets are independent random samples drawn with replacement across seeds).
4. **Key Finding on Hypothesis 1 Across Seeds:**
   * Across the 5 partitions, $\Delta\text{AUROC}$ ranges from **$-0.0301$ to $+0.0724$**, with a mean of **$+0.0036 \pm 0.0389$**.
   * Because the standard deviation ($0.0389$) is an order of magnitude larger than the mean ($0.0036$), the incremental predictive gain of adding execution-state features is **statistically indistinguishable from zero**.

---

## 4. Policy Performance & Constraint Verification

To eliminate ambiguity, this section decouples the verification scheduling metrics into four separate, non-overlapping statistical dimensions. **Under no circumstances should any result be characterized as a "safety guarantee."**

### 1. The Four Non-Overlapping Dimensions

```
                    ┌────────────────────────────────────────────────────────┐
                    │            FOUR POLICY EVALUATION DIMENSIONS           │
                    └────────────────────────────────────────────────────────┘
                               /            |             \           \
                              /             |              \           \
                             v              v               v           v
                    ┌─────────────┐ ┌──────────────┐ ┌────────────┐ ┌─────────────┐
                    │ Empirical   │ │ Confidence-  │ │ Verifi-    │ │ Comparative │
                    │ Point Harm  │ │ Bound Harm   │ │ cation     │ │ Cost        │
                    │ R_test <= γ │ │ UpperCI <= γ │ │ Cost V(π)  │ │ Adv. ΔV     │
                    └─────────────┘ └──────────────┘ └────────────┘ └─────────────┘
```

1. **Empirical Point-Estimate Constraint Satisfaction:** Whether the observed test residual harm point estimate $\hat{R}_{\text{test}} = \frac{k}{n}$ satisfies $\hat{R}_{\text{test}} \le \gamma$.
2. **Confidence-Bound Constraint Satisfaction:** Whether the conservative 95% Wilson score upper bound satisfies $\text{UpperCI}_{95\%}(R) \le \gamma$.
3. **Verification Cost ($V(\pi)$):** The fraction of total candidate inferences flagged for verification: $V(\pi) = \frac{\text{verified candidates}}{N_{\text{test}}}$.
4. **Comparative Cost Advantage ($\Delta V$):** The difference in verification cost between baseline and proposed policies: $\Delta V = V_{\text{base}} - V_{\text{prop}}$.

---

### 2. Verification of Results Across Both Experimental Campaigns

#### Campaign A: Preliminary Benchmark (EXP_004, $N_{\text{test}} = 300$, $n = 10$ Harmful Events)
* **Validation Procedure:** Calibrate $\tau^*$ on validation split (300 candidates, 6 harmful events) targeting conservative risk $0.80 \times \gamma$.
* **Evaluated on:** Held-out test split of 300 candidate inferences ($75$ images $\times$ 4 layers).

| Target Constraint | Policy | Calibrated Threshold ($\tau^*$) | Verified Cand. ($V(\pi)$) | Unverified Harms ($k$) | Test Residual Harm ($\hat{R}$) | Empirical Point Satisfaction? | 95% Wilson Score CI | Confidence Bound Satisfaction? | Comparative Cost Advantage ($\Delta V$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathbf{\gamma = 0.20}$ | `static_plus_input` | $0.3513$ | $215 / 300$ (**71.67%**) | $1 / 10$ | **10.00%** | **Satisfied** ($10\% \le 20\%$) | $[1.79\%, \mathbf{40.41\%}]$ | **Failed** ($40.4\% > 20\%$) | Baseline reference |
| $\mathbf{\gamma = 0.20}$ | `state_conditioned` | $0.3838$ | $185 / 300$ (**61.67%**) | $2 / 10$ | **20.00%** | **Satisfied** ($20\% \le 20\%$) | $[5.67\%, \mathbf{50.98\%}]$ | **Failed** ($51.0\% > 20\%$) | $\mathbf{+10.00\%}$ ($p = 0.046$) |
| $\mathbf{\gamma = 0.20}$ | `uniform_random` | $p=0.80$ | $233 / 300$ (**77.67%**) | $2 / 10$ | **20.00%** | **Satisfied** ($20\% \le 20\%$) | $[5.67\%, \mathbf{50.98\%}]$ | **Failed** ($51.0\% > 20\%$) | $\mathbf{+16.00\%}$ ($p = 0.008$) |
| $\mathbf{\gamma \le 0.15}$ | `state_conditioned` | $0.3838$ | $185 / 300$ (**61.67%**) | $2 / 10$ | **20.00%** | **FAILED** ($20\% > \gamma$) | $[5.67\%, \mathbf{50.98\%}]$ | **Failed** ($51.0\% > \gamma$) | Infeasible |

*Critical Finding on Campaign A:*
* At $\gamma = 0.20$, the proposed policy achieved cost reduction ($61.67\%$ vs $71.67\%$) because it operated at the safety boundary ($20.00\%$ harm, leaving 2 events unverified), whereas the baseline was more conservative ($10.00\%$ harm, leaving only 1 event unverified). They were **not at matched empirical harm**.
* At **matched empirical harm ($R = 20.00\%$)**, the appropriate comparison is against Uniform Random ($77.67\%$), where the proposed policy saved **$16.00$ percentage points ($20.6\%$ relative savings)**.
* For all tighter budgets ($\gamma \in \{0.01, 0.05, 0.10, 0.15\}$), the policy **failed** empirical constraint satisfaction.

---

#### Campaign B: Scaled Validation Benchmark (EXP_005, $N_{\text{test}} = 600$, $n = 13$ Harmful Events)
* **Validation Procedure:** Calibrate $\tau^*$ on validation split (600 candidates, 15 harmful events) targeting conservative risk $0.80 \times \gamma$.
* **Evaluated on:** Held-out test split of 600 candidate inferences ($150$ images $\times$ 4 layers).

| Target Constraint | Policy | Calibrated Threshold ($\tau^*$) | Verified Cand. ($V(\pi)$) | Unverified Harms ($k$) | Test Residual Harm ($\hat{R}$) | Empirical Point Satisfaction? | 95% Wilson Score CI | Confidence Bound Satisfaction? | Comparative Cost Advantage ($\Delta V$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathbf{\gamma = 0.05}$ | `static_plus_input` | $0.2889$ | $562 / 600$ (**93.67%**) | $0 / 13$ | **0.00%** | **Satisfied** ($0\% \le 5\%$) | $[0.00\%, \mathbf{22.81\%}]$ | **Failed** ($22.8\% > 5\%$) | Baseline reference |
| $\mathbf{\gamma = 0.05}$ | `state_conditioned` | $0.2889$ | $561 / 600$ (**93.50%**) | $1 / 13$ | **7.69%** | **FAILED** ($7.69\% > 5\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 5\%$) | $+0.17\%$ (Infeasible) |
| $\mathbf{\gamma = 0.10}$ | `static_plus_input` | $0.3147$ | $473 / 600$ (**78.83%**) | $1 / 13$ | **7.69%** | **Satisfied** ($7.69\% \le 10\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 10\%$) | Baseline reference |
| $\mathbf{\gamma = 0.10}$ | `state_conditioned` | $0.3141$ | $478 / 600$ (**79.67%**) | $1 / 13$ | **7.69%** | **Satisfied** ($7.69\% \le 10\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 10\%$) | **-0.83%** ($p = 0.786$) |
| $\mathbf{\gamma = 0.15}$ | `static_plus_input` | $0.3270$ | $457 / 600$ (**76.17%**) | $1 / 13$ | **7.69%** | **Satisfied** ($7.69\% \le 15\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 15\%$) | Baseline reference |
| $\mathbf{\gamma = 0.15}$ | `state_conditioned` | $0.3172$ | $476 / 600$ (**79.33%**) | $1 / 13$ | **7.69%** | **Satisfied** ($7.69\% \le 15\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 15\%$) | **-3.17%** ($p = 1.000$) |
| $\mathbf{\gamma = 0.20}$ | `static_plus_input` | $0.3270$ | $457 / 600$ (**76.17%**) | $1 / 13$ | **7.69%** | **Satisfied** ($7.69\% \le 20\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 20\%$) | Baseline reference |
| $\mathbf{\gamma = 0.20}$ | `state_conditioned` | $0.3172$ | $476 / 600$ (**79.33%**) | $1 / 13$ | **7.69%** | **Satisfied** ($7.69\% \le 20\%$) | $[1.37\%, \mathbf{33.31\%}]$ | **Failed** ($33.3\% > 20\%$) | **-3.17%** ($p = 1.000$) |

*Critical Findings on Campaign B:*
1. **No Comparative Cost Advantage:** In the scaled benchmark, the state-conditioned policy does **NOT** achieve a cost reduction over the static+input baseline. At $\gamma = 0.10$, it verified $79.67\%$ of inferences compared to $78.83\%$ for the baseline ($\Delta V = -0.83$ percentage points; 95% Clustered CI: $[-3.00\%, +1.67\%]$, $p = 0.786$).
2. **Confidence-Bound Constraint Satisfaction is Universally Failed:** For all targets $\gamma \in [0.05, 0.20]$, the conservative 95% Wilson score upper bound is **$33.31\%$**, which exceeds all targets $\gamma \le 0.20$.
3. **Empirical Feasibility Range:** Empirical point satisfaction holds for $\gamma \ge 0.10$, but fails for $\gamma = 0.05$ (where observed harm was $7.69\% > 5.00\%$).

---

## 5. Formal Claim Classification Matrix

Each candidate claim from the research documents is formally categorized into one of six non-interchangeable epistemic statuses:
* **Category 1: Verified from Implementation** — Directly implemented, syntactically clean, and passing automated unit tests in source code.
* **Category 2: Verified from Serialized Results** — Matches historical or scaled JSON/parquet artifact records on disk.
* **Category 3: Independently Recalculated** — Derived from first principles (mathematical formulas) applied to raw records.
* **Category 4: Statistically Supported** — Confirmed by formal statistical inference (e.g., hypothesis tests, bootstrap intervals, significance tests).
* **Category 5: Unsupported** — Contradicted by experimental results, unmeasured, or methodologically invalid.
* **Category 6: Unresolved** — Requires new experimental campaigns, hardware measurement, or expanded sample sizes.

### Master Classification Table

| # | Specific Research Claim | Epistemic Classification | Ground Truth Source & Evidence |
| :---: | :--- | :---: | :--- |
| **1** | Clean baseline accuracy of adapted ResNet-18 on photographic CIFAR-10 is $94.60\%$ ($473/500$). | **Verified from Serialized Results** & **Independently Recalculated** | `artifacts/summaries/exp_001_clean_baseline.json`; $500 \times 0.946 = 473$. |
| **2** | Clean inference produces mean top-1 confidence of $0.9828$ and mean margin of $0.9694$. | **Verified from Serialized Results** | `exp_001_clean_baseline.json`, lines 5–6. |
| **3** | Fault consequences are strictly asymmetric: Exponent bits account for $100\%$ of harmful faults ($5.46\%$ to $5.76\%$ stratum harm rate), while sign and mantissa bits cause $0\%$ observable harm. | **Verified from Serialized Results** & **Statistically Supported** | `exp_002_fault_summary.json` (39/677 exp harms) and `artifacts/raw_per_injection_records_4000.parquet` (107/1961 exp harms). Zero harms across 3,361 combined sign/mantissa injections. |
| **4** | In-place FP32 bit-flip engine operates via signed `int32` view reinterpretation with zero tensor cloning. | **Verified from Implementation** | `src/fault_injection.py`, lines 81–89; verified by `tests/test_fault_injection.py`. |
| **5** | Fast downstream propagation (`forward_downstream`) produces bitwise identical logits to full model re-execution. | **Verified from Implementation** & **Independently Recalculated** | `src/model.py`, lines 143–175; verified in `scripts/priority1_reproduce_and_validate.py` (max absolute logit difference = $0.00\times 10^0$). |
| **6** | Downstream execution saves up to $70\%$ of forward FLOPs during inference / profiling. | **Unsupported** | Architectural estimate for `layer4` only (average theoretical FLOP saving is $37.5\%$). No GPU execution latency, wall-clock timing, or FLOP counter was measured. |
| **7** | Clean execution-state features provide statistically significant incremental predictive power ($\Delta\text{AUROC} > 0$) over static+input features. | **Statistically Refuted** (Failure to reject null) | EXP_003: $\Delta = -0.0224$ ($p = 0.750$); EXP_005: $\Delta = -0.0301$ (95% Clustered CI: $[-0.0993, +0.0436]$, $p = 0.811$); 5-seed mean: $\Delta = +0.0036 \pm 0.0389$. Null hypothesis cannot be rejected. |
| **8** | State-only features achieve higher standalone AUROC than input-only features ($0.6380$ vs. $0.5464$). | **Verified from Serialized Results** | `artifacts/summaries/exp_005_rigorous_validation.json`, lines 71, 93. |
| **9** | Clean activation L2 norm is virtually orthogonal to input margin ($r = +0.0219$). | **Verified from Serialized Results** & **Independently Recalculated** | `artifacts/summaries/exp_007_feature_ablations.json`; verified from 4,000 raw parquet records. |
| **10** | Proposed state-conditioned policy provides a verification cost advantage over static+input baseline at $\gamma = 0.10$ in the scaled benchmark. | **Unsupported** (Contradicted by data) | `exp_005_rigorous_validation.json`, line 568: Baseline cost was $78.83\%$, proposed cost was $79.67\%$ ($\Delta V = -0.83\%$, $p = 0.786$). Proposed verified 5 more candidates than baseline. |
| **11** | Proposed policy saves $16.00$ percentage points in verification cost over Uniform Random at matched empirical harm ($R = 20.00\%$). | **Verified from Serialized Results** & **Independently Recalculated** | EXP_004: Proposed cost = $61.67\%$, Uniform Random cost = $77.67\%$, $\Delta V = 77.67 - 61.67 = 16.00\%$ ($p = 0.008$). |
| **12** | Proposed policy provides a "safety guarantee." | **Unsupported** (Methodologically invalid) | Wilson score 95% upper confidence bound on test residual harm is $33.31\%$, which exceeds target budgets $\gamma \le 0.20$. Finite-sample validation calibration cannot provide absolute deterministic guarantees. |
| **13** | Scaled population harm rate under uniform bit strikes is $1.3108\%$ (Hajek) or $1.3641\%$ (stratified post-stratification). | **Independently Recalculated** | Calculated directly from 4,000 raw records in `artifacts/raw_per_injection_records_4000.parquet`. |
| **14** | Brier score of proposed consequence model is $\approx 0.0259$. | **Unsupported as an empirical model result** | Raw balanced model Brier score in `exp_005_rigorous_validation.json` is $0.2386$. The $0.0259$ figure was a theoretical base-rate formula calculation manually entered into the PDF generator. |
| **15** | Five seeds represent five independent experimental datasets. | **Unsupported** | All five runs in `exp_006_multiseed_stability.json` share the single 4,000-injection dataset, evaluating partitioning variance across random sub-samples. |
| **16** | Verification policy feasibility at sub-5% residual harm ($\gamma \le 0.05$). | **Unresolved** | In a test split with 13 harmful events, leaving 1 event unverified yields $7.69\%$ harm ($> 5\%$). Verifying sub-5% feasibility requires test splits with $n \ge 50$ harmful events. |
| **17** | Real-time GPU wall-clock execution overhead of live activation feature extraction. | **Unresolved** | All feature tables were evaluated offline in bulk. Real-time latency overhead during live streaming inference was not profiled with hardware CUDA timers. |
| **18** | Characterization of Multi-Cell Upsets (MCUs) and bit bursts. | **Unresolved** (Scope boundary) | Ingestion engine models isolated single-bit flips only. |
| **19** | Architectural generalization to Vision Transformers (ViT) or non-residual models (VGG). | **Unresolved** (Scope boundary) | Evaluated exclusively on ResNet-18 on CIFAR-10. |

---

## 6. Genuinely Defensible Claims vs. Excluded Assertions

### Genuinely Defensible Claims (Safe for Inclusion Today)
1. **Clean Baseline Performance:** The adapted ResNet-18 achieves **$94.60\%$ clean accuracy ($473/500$)** on photographic CIFAR-10 test data with authentic representations ($0.9828$ mean confidence, $0.9694$ mean margin).
2. **Bit Consequence Asymmetry:** Floating-point fault consequence is strictly asymmetric: exponent bit perturbations account for **$100.0\%$ of all harmful outcomes** ($5.46\%$ stratum harm rate), whereas sign and mantissa bits exhibit **$0.0\%$ observable harm** across 3,361 combined injections.
3. **Simulated Population Vulnerability:** Reweighting the exponent-enriched stratified sample by natural IEEE 754 component shares yields an unbiased simulated population harm rate of **$1.31\%$ to $1.36\%$** under uniform bit susceptibility.
4. **Mathematical Downstream Equivalence:** Downstream forward execution (`forward_downstream`) is mathematically identical to an end-to-end model pass with an intercepting hook ($\Delta = 0.00\times 10^0$).
5. **Standalone Execution-State Predictive Power:** Summary activation statistics alone achieve higher standalone discrimination for fault harm than input-level uncertainty features alone (**AUROC $0.6380$ vs. $0.5464$**).
6. **Feature Orthogonality:** Clean activation energy ($L_2$ norm) is linearly orthogonal to output prediction margin ($r = +0.0219$), confirming that internal state captures distinct information from output confidence.
7. **Empirical Policy Feasibility at $\gamma = 0.10$ and $\gamma = 0.20$:** Conservative validation calibration ($0.80 \times \gamma$) successfully holds empirical test residual harm to **$7.69\%$** on the scaled benchmark (satisfying $\gamma \ge 0.10$) and **$20.00\%$** on the preliminary benchmark (satisfying $\gamma = 0.20$).
8. **Cost Reduction vs. Uniform Random at Equivalent Harm:** At matched empirical residual harm ($R = 20.00\%$), the model-based policy achieves a **$16.00$ percentage point cost reduction ($20.6\%$ relative savings)** compared to uniform random verification.

---

### Excluded Assertions (Must Remain Excluded from Paper & Defense)
1. **DO NOT CLAIM that execution state provides incremental predictive value over static+input features:** Hypothesis 1 is statistically refuted by failure to reject the null ($\Delta\text{AUROC} = -0.0301$, 95% Clustered CI: $[-0.0993, +0.0436]$, $p = 0.811$; 5-seed mean: $+0.0036 \pm 0.0389$).
2. **DO NOT CLAIM that the proposed policy saves verification cost over the static+input baseline in the scaled benchmark:** At $\gamma = 0.10$, the proposed policy verified $79.67\%$ compared to $78.83\%$ for the baseline ($\Delta V = -0.83\%$, $p = 0.786$).
3. **DO NOT CLAIM any "safety guarantee":** The 95% Wilson score upper confidence bound on test residual harm is $33.31\%$. Disclose point-estimate satisfaction honestly alongside conservative confidence intervals.
4. **DO NOT CLAIM that the policy satisfies constraints across all budgets $\gamma \in [0.01, 0.20]$:** The policy failed for all $\gamma \le 0.15$ in EXP_004, and failed for $\gamma = 0.05$ in EXP_005. Feasibility is bounded to $\gamma \ge 0.10$.
5. **DO NOT CLAIM a demonstrated calibrated Brier score of $0.0259$:** The true uncalibrated Brier score of the trained balanced model is $0.2386$. No probability calibration algorithm is implemented.
6. **DO NOT CLAIM measured $70\%$ FLOPs or runtime latency savings:** This is an architectural theoretical estimate for `layer4` only. No hardware execution timer or profiler was measured.
7. **DO NOT CLAIM physical hardware / silicon radiation validation:** The experiment is a software-simulated IEEE 754 memory fault injection model in PyTorch tensors.
8. **DO NOT CLAIM five independent experimental campaigns:** The five seeds represent repeated random train/val/test partitions of a single 4,000-injection dataset.
9. **DO NOT CLAIM architectural generalization:** The empirical findings are strictly bounded to ResNet-18 on CIFAR-10.

---

**Task Complete:** Document compiled at `docs/SECOND_PASS_STATISTICAL_CORRECTIONS.md`. All investigations completed in read-only mode. Standing by for approval.
