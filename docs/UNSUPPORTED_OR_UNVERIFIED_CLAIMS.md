# Unsupported or Unverified Claims Audit

**Project:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*  
**Document:** Critical Audit of Master Document Claims vs. Implemented Evidence  
**Date:** October 2026  

---

## 1. Overview & Academic Purpose

A core requirement of academic peer review and scientific rigor is maintaining an unyielding demarcation between **empirically verified facts**, **theoretical approximations**, and **unsupported claims**. 

The [`PROJECT_MASTER_DOCUMENT.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/PROJECT_MASTER_DOCUMENT.md) serves as a broad capstone context document; however, several assertions within it are either partially supported, methodologically overgeneralized, or completely unsupported by the underlying code and artifacts.

This document enumerates every such claim, analyzes its root cause, and provides the necessary scientific correction required for drafting an honest, defensible research paper.

---

## 2. Itemized Ledger of Unsupported & Unverified Claims

### Claim 1: "Verification Policy Strictly Satisfies Constraints across Budgets $\gamma \in [0.01, 0.20]$"
- **Master Document Reference:** Section 4.4, Section 6.4, Table 6.4
- **What is Claimed:** The text implies that the validation-calibrated policy allows the operator to select any target constraint $\gamma \in [0.01, 0.20]$ and satisfy it on the test set.
- **Audit Ground Truth:**
  - In `artifacts/summaries/exp_004_pareto_results.json`:
    * Target $\gamma = 0.01$: Test harm = **$20.00\%$** ($2 / 10$) $\implies$ **Constraint FAILED** ($0.20 > 0.01$).
    * Target $\gamma = 0.05$: Test harm = **$20.00\%$** ($2 / 10$) $\implies$ **Constraint FAILED** ($0.20 > 0.05$).
    * Target $\gamma = 0.10$: Test harm = **$20.00\%$** ($2 / 10$) $\implies$ **Constraint FAILED** ($0.20 > 0.10$).
    * Target $\gamma = 0.15$: Test harm = **$20.00\%$** ($2 / 10$) $\implies$ **Constraint FAILED** ($0.20 > 0.15$).
    * Target $\gamma = 0.20$: Test harm = **$20.00\%$** ($2 / 10$) $\implies$ **Constraint SATISFIED** ($0.20 \le 0.20$).
  - In `src/statistical_analysis.py` and `exp_004_pareto_results.json`, the field `valid_same_constraint_comparison` is explicitly `false` for $\gamma \in \{0.01, 0.05, 0.10, 0.15\}$, and `true` only for $\gamma = 0.20$.
- **Why This Happened:** The validation split contained only $\approx 5$ to $6$ positive harmful events. Conservative calibration ($0.80 \times \gamma$) requires $R_{\text{val}} \le 0.80 \times \gamma$. For all $\gamma \le 0.20$, $0.80 \times \gamma \le 0.160 < 1/6$. Consequently, the algorithm was forced to eliminate $100\%$ of validation harmful events, collapsing the threshold to a single value ($\tau^* = 0.38375858$) for all budgets. On the test set (10 harmful events), 2 events fell below this threshold, yielding $R_{\text{test}} = 20.00\%$ universally.
- **Scientific Paper Guidance:** Do **NOT** claim that the policy satisfies constraints across a spectrum of budgets. Clearly state that the policy is feasible **only at $\gamma = 0.20$**, and explain the validation threshold collapse caused by low sample power.

---

### Claim 2: "Saves up to 70% of Forward FLOPs during Offline Ground-Truth Generation"
- **Master Document Reference:** Section 5.4, Section 7, Section 9 (Slide 7)
- **What is Claimed:** `forward_downstream()` saves up to $70\%$ of forward FLOPs during fault profiling without altering mathematical logits.
- **Audit Ground Truth:**
  - Mathematical logit invariance is verified bitwise ($\Delta = 0.0$ across all 4 layers).
  - However, the "70% FLOPs savings" is a theoretical back-of-the-envelope architectural estimate for `layer4` injections (which skips stem and layers 1–3, accounting for $\approx 75\%$ of ResNet-18 forward FLOPs).
  - When faults are injected uniformly across `layer1`, `layer2`, `layer3`, and `layer4`, the theoretical FLOPs saved are approximately $0\%$, $25\%$, $50\%$, and $75\%$ respectively, yielding an average theoretical saving of:
    $$\frac{0\% + 25\% + 50\% + 75\%}{4} = \mathbf{37.5\%}$$
  - Crucially, **no wall-clock latency, GPU power, or FLOP counter profiling was ever executed**. The actual runtime savings in PyTorch on GPU are further mitigated by kernel launch overheads and intermediate tensor indexing.
- **Scientific Paper Guidance:** Demarcate this as an **architectural theoretical estimate**, not an empirically measured hardware execution time saving. Cite the average theoretical saving of $\approx 37.5\%$ alongside the peak of $\approx 75\%$ for `layer4`.

---

### Claim 3: "Same-Constraint Comparison Saves 13.95% Verification Budget at Equivalent Safety"
- **Master Document Reference:** Section 1 (Item 6), Section 6.4 (Item 1), Section 10 (Q3)
- **What is Claimed:** The proposed policy saves $10.00$ percentage points in verification budget ($13.95\%$ relative reduction) compared to the static+input baseline at equivalent safety.
- **Audit Ground Truth:**
  - At target $\gamma = 0.20$:
    * Baseline (`static_plus_input`): Verification Cost = $71.67\%$, Test Residual Harm = **$10.00\%$** ($1 / 10$ unverified harmful event).
    * Proposed (`state_conditioned_proposed`): Verification Cost = $61.67\%$, Test Residual Harm = **$20.00\%$** ($2 / 10$ unverified harmful events).
  - Both policies strictly satisfy the upper bound condition ($R \le 0.20$).
  - However, they do **not** operate at equivalent safety! The baseline achieved $10.00\%$ harm (leaving only 1 harm unverified), whereas the proposed policy achieved $20.00\%$ harm (leaving 2 harms unverified). The proposed policy achieved its cost reduction partly by utilizing the allowable safety slack up to the boundary.
  - The only baseline that achieved the **exact same residual harm level ($R = 20.00\%$)** was Uniform Random, which had a cost of $77.67\%$. Comparing proposed ($61.67\%$) vs Uniform Random ($77.67\%$) at identical harm yields a verified saving of **$16.00$ percentage points ($20.6\%$ relative savings)**.
- **Scientific Paper Guidance:** Be scrupulously honest. Explain that under the $\gamma \le 0.20$ constraint, the proposed policy saves $10.00$ percentage points ($13.95\%$) over static+input while operating closer to the allowable safety ceiling ($20\%$ vs $10\%$). Emphasize that at **identical empirical residual harm ($20.00\%$)**, the proposed policy saves $16.00$ percentage points ($20.6\%$) over uniform random verification.

---

### Claim 4: "Hardware-Accurate Physical Single-Event Upset (SEU) Validation"
- **Master Document Reference:** Section 1, Section 2, Section 4.1
- **What is Claimed:** The fault model is described as capturing physical SRAM/DRAM Single-Event Upsets caused by cosmic radiation, voltage droop, and thermal fluctuations.
- **Audit Ground Truth:**
  - The implementation is purely a **software-level simulation** via PyTorch tensor view reinterpretation (`tensor.view(torch.int32)` with `torch.bitwise_xor`).
  - It does not simulate:
    * Physical SRAM/DRAM charge decay or silicon bitcell capacitance.
    * Rowhammer effects, wordline/bitline parasitic coupling, or supply voltage droop dynamics.
    * Multi-Cell Upsets (MCUs) or cluster upsets (which account for 10%–30% of physical radiation faults).
    * Memory controller ECC logic (Single-Error-Correction, Double-Error-Detection / SEC-DED).
    * Faults in registers, ALUs, memory buses, or address decoders.
- **Scientific Paper Guidance:** Explicitly define the work as a **software-simulated activation memory fault model**. Do not claim physical silicon validation.

---

### Claim 5: "Real-Time Runtime Verification Scheduling"
- **Master Document Reference:** Section 1, Section 2, Section 11
- **What is Claimed:** The proposed mechanism can act as an online memory verification scheduler in deployed edge devices.
- **Audit Ground Truth:**
  - The repository implements an **offline evaluation pipeline**.
  - All features are extracted in bulk, written to tabular dataframes, and evaluated post-hoc.
  - No real-time runtime scheduler (e.g. C++/CUDA execution hooks, custom memory allocator, or hardware RTL) is implemented.
  - Extracting clean execution-state statistics ($L_2$ norm, variance, sparsity, max abs, saturation ratio) during forward inference requires additional memory read passes over intermediate activation tensors, adding computational latency that has not been profiled or quantified.
- **Scientific Paper Guidance:** Acknowledge this as an offline proof-of-concept study. State that developing a low-overhead hardware monitor for activation statistics is an open engineering challenge for future work.

---

### Claim 6: Discrepancy in Composite Harm Formulation
- **Master Document Reference:** Section 4.2 (Line 156) vs `src/outcome_metrics.py` (Line 123)
- **What is Claimed in Text:**
  $$Y = \mathbb{I}(\Delta\hat{y} = 1 \;\lor\; \mathcal{N}_{\text{nonfinite}} = 1 \;\lor\; D_{\text{rel}} \ge 0.50)$$
- **What is Implemented in Code:**
  $$Y = \mathbb{I}(\Delta\hat{y} = 1 \;\lor\; \mathcal{N}_{\text{nonfinite}} = 1 \;\lor\; D_\infty \ge 2.0 \;\lor\; D_{\text{rel}} \ge 0.20)$$
- **Audit Ground Truth:**
  - In `configs/baseline.yaml` (lines 48–49) and `src/outcome_metrics.py` (lines 97–98), `tau_inf` is set to $2.0$ and `tau_rel` is set to $0.20$.
  - The text in `PROJECT_MASTER_DOCUMENT.md` contained an un-synchronized threshold of $0.50$ and omitted the absolute disturbance criterion $D_\infty \ge 2.0$.
- **Scientific Paper Guidance:** Use the code implementation definition ($D_\infty \ge 2.0 \lor D_{\text{rel}} \ge 0.20$).

---

### Claim 7: Realistic Natural Fault Distribution vs. Stratified Sampling Bias
- **Master Document Reference:** Section 6.2
- **What is Claimed:** 2,000 controlled bit flips provide an accurate profile of real-world neural network memory vulnerability.
- **Audit Ground Truth:**
  - The fault injector used `strategy="stratified"` (`experiments/run_experiment.py`, line 176), allocating $33.3\%$ probability to sign, exponent, and mantissa fields.
  - In natural physical memory, bit flips occur uniformly at random across all 32 bits ($25.0\%$ exponent, $71.875\%$ mantissa, $3.125\%$ sign).
  - Because exponent bits caused 100% of all harmful faults, stratified sampling oversampled harmful candidates by $\frac{33.3\% - 25.0\%}{25.0\%} = +33.3\%$.
  - The true physical memory harm rate under uniform random bit strikes would be $\approx 1.44\%$, rather than the measured $1.95\%$.
- **Scientific Paper Guidance:** Report the stratified sampling methodology transparently as an accelerated testing technique (designed to capture sufficient exponent events for statistical evaluation) and present the physical-equivalent reweighted harm rate ($\approx 1.44\%$).

---

### Claim 8: The Historical 11.40% Accuracy Baseline
- **Master Document Reference:** Section 1 (Item 1), Section 10 (Q1)
- **What was Claimed Historically:** Previous prototypes yielded $11.40\%$ accuracy.
- **Audit Ground Truth:** The $11.40\%$ figure was produced by running an uninitialized ResNet-18 on synthetic Gaussian tensors (chance accuracy on 10 classes is $10\%$). It did not represent an evaluation on CIFAR-10. This was fully corrected by loading `models/resnet18_cifar10.pth` ($94.60\%$ clean accuracy).
- **Scientific Paper Guidance:** Do not present $11.40\%$ as a baseline model accuracy in the paper. Present the authentic $94.60\%$ baseline directly, and note in the methodology section that pre-trained weights were verified to avoid random-initialization artifacts.

---

### Claim 9: The Historical 23.08% Constraint Violation
- **Master Document Reference:** Section 1 (Item 5), Section 10 (Q2)
- **What was Claimed Historically:** Previous prototypes suffered a $23.08\%$ test residual harm violation at target $\gamma = 0.20$.
- **Audit Ground Truth:** In an earlier run with 13 test harmful events, uncalibrated validation calibration picked a threshold that left 3 events unmitigated ($3 / 13 = 23.08\% > 0.20$). Conservative calibration ($0.80 \times \gamma$) corrected this at $\gamma = 0.20$ to exactly $20.00\%$ ($2 / 10$).
- **Scientific Paper Guidance:** Discuss the $23.08\%$ historical failure as motivation for adopting conservative calibration ($0.80 \times \gamma$) in safety-critical scheduling.

---

### Claim 10: Architectural Generalization to Other Models
- **Master Document Reference:** Section 11 (Threats to Validity)
- **What is Claimed:** The framework is applicable to general deep neural networks.
- **Audit Ground Truth:** Evaluated exclusively on ResNet-18 on CIFAR-10. Non-residual networks (VGG), MobileNets with depthwise separable convolutions, and Vision Transformers (ViT) with self-attention have not been implemented or tested. Skip connections in ResNet-18 provide residual damping that is absent in plain feedforward architectures.
- **Scientific Paper Guidance:** Explicitly bound the empirical claims to ResNet-18, and frame architectural generalization as future work.
