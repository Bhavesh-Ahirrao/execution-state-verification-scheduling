# Research Evidence & Implementation Audit

**Project:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*  
**Document:** Technical Evidence Package & Scientific Implementation Audit  
**Date:** October 2026  
**Status:** Completed Independent Source Code and Artifact Audit  

---

## Executive Summary of Audit

This document establishes an independent, source-grounded scientific evidence audit of the research project **"Execution-State-Conditioned Verification Scheduling for Neural Network Memory"**. 

Every claim, configuration, numerical result, and architectural feature reported in [`PROJECT_MASTER_DOCUMENT.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/PROJECT_MASTER_DOCUMENT.md) and associated documentation has been verified against the underlying Python source code ([`src/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src)), configuration files ([`configs/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/configs)), automated test suites ([`tests/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests)), data stores ([`data/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/data)), models ([`models/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/models)), and serialized JSON artifacts ([`artifacts/summaries/`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/)).

### Core Audit Verdict:
1. **Algorithmic Implementation:** The core PyTorch experimental pipeline—comprising ResNet-18 forward hooks, bit-level FP32 fault injection via zero-copy PyTorch signed `int32` view reinterpretation, fast downstream propagation, disjoint input-identity dataset partitioning, nested consequence estimators, bootstrap hypothesis testing, and 5 validation-calibrated verification policies—is **fully implemented, syntactically clean, and supported by 32 passing unit/integration tests** (100% green in 65.22s on an NVIDIA GeForce RTX 3050 Laptop GPU).
2. **Dataset & Baseline Accuracy:** The clean baseline accuracy is verified at **$94.60\%$** on 500 genuine photographic CIFAR-10 test images from `data/cifar10_test.parquet` using authentic pre-trained weights (`models/resnet18_cifar10.pth`, SHA256: `F656242526B567DBD46857276ACBCFCB4EE74A7F8A7AE5E56557B7E8FA5D914A`). The historical $11.40\%$ accuracy reported in earlier prototype logs was caused by evaluating an untrained ResNet-18 on synthetic tensors and has been superseded.
3. **Hypothesis 1 (Predictive Value):** In the realistic, non-leaked pre-fault setting (excluding post-fault bit indices), compile-time static features achieve a baseline AUROC of **$0.7897$**. Adding clean execution-state features yields $\Delta\text{AUROC} = -0.0224$ ($95\%\text{ CI}: [-0.0901, +0.0531]$, empirical $p = 0.750$). Thus, **the global predictive null hypothesis $\mathcal{H}_{0, \text{pred}}$ cannot be rejected**. Clean execution state does not improve global, threshold-free AUROC ranking.
4. **Hypothesis 2 (Policy Cost Savings & Constraint Feasibility):** Under conservative validation calibration ($0.80 \times \gamma$), the proposed state-conditioned policy achieves test residual harm of **$20.00\%$** ($2 / 10$ unverified harmful events; $95\%$ Wilson score CI: $[0.0567, 0.5098]$) at a verification cost of **$61.67\%$** ($185 / 300$ candidates verified).
   - At target $\gamma = 0.20$, the policy **strictly satisfies** the constraint ($R = 0.20 \le 0.20$).
   - At tighter targets ($\gamma \in \{0.01, 0.05, 0.10, 0.15\}$), the policy **fails** the constraint ($R = 0.20 > \gamma$). Due to small validation sample power (only ~6 positive harmful events in validation), conservative calibration collapses all thresholds to a single operating point ($\tau^* = 0.3838$), preventing calibration to tighter targets.
   - The historical $23.08\%$ test residual harm occurred in an earlier prototype without conservative calibration ($3/13$ unverified events in a different split) and was mitigated at $\gamma = 0.20$ by the $0.80 \times \gamma$ safety multiplier.

---

## 1. Implementation Status Audit Matrix

| Component / Subsystem | Implementation Status | Supporting Source File(s) | Supporting Test / Artifact | Notes & Scientific Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet-18 Adapted Stem** | **Fully Implemented** | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L43-L57) | [`tests/test_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_model.py#L30-L68) | Replaces $7 \times 7$ conv with $3 \times 3$ stride 1 conv; maxpool replaced by `nn.Identity()`. Preserves $32 \times 32$ spatial feature map. |
| **Forward Hooks & Activation Capture** | **Fully Implemented** | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L74-L96) | [`tests/test_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_model.py#L69-L82) | Hooks on `layer1`-`layer4`. Detaches activations. Logit invariance test confirms clean forward output is unaffected ($\Delta < 10^{-6}$). |
| **Clean Execution-State Statistics** | **Fully Implemented** | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L177-L219) | [`tests/test_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_model.py#L83-L118) | Computes per-sample L2 norm, variance, sparsity ratio, max abs, and saturation ratio (>3 std). All bounded and finite. |
| **In-Place FP32 Bit-Flip Engine** | **Fully Implemented** | [`src/fault_injection.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/fault_injection.py#L53-L91) | [`tests/test_fault_injection.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_fault_injection.py#L36-L89) | Native PyTorch `tensor.view(torch.int32)` with `torch.bitwise_xor`. Mask $-2147483648$ for bit 31; spatial isolation test confirms only targeted coordinate is mutated. |
| **IEEE-754 Bit Classification** | **Fully Implemented** | [`src/fault_injection.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/fault_injection.py#L22-L39) | [`tests/test_fault_injection.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_fault_injection.py#L19-L35) | Categorizes bit 31 as SIGN, bits 23–30 as EXPONENT, bits 0–22 as MANTISSA. Tested against boundary errors. |
| **Fast Downstream Propagation** | **Fully Implemented** | [`src/model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/model.py#L143-L175) | Independent validation | Bypasses unaffected upstream layers. Bitwise numerical equivalence to standard forward confirmed ($\Delta = 0.0$). FLOPs savings are theoretical estimates, not hardware timer measurements. |
| **Outcome Metrics ($D_\infty, D_{\text{rel}}, \Delta\text{pred}, \text{NaN}, Y$)** | **Fully Implemented** | [`src/outcome_metrics.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/outcome_metrics.py#L24-L133) | [`tests/test_outcomes.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_outcomes.py#L19-L99) | Computes logit deviations, classification flips, non-finite checks, and composite harm $Y$. Thresholds: $\tau_\infty = 2.0$, $\tau_{\text{rel}} = 0.20$. |
| **Disjoint Partitioning (Zero-Leakage)** | **Fully Implemented** | [`src/feature_extraction.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/feature_extraction.py#L121-L162) | [`tests/test_consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_consequence_model.py#L133-L152) | Strictly partitions unique `sample_id`s (70% Train, 15% Val, 15% Test). Set intersection tests verify 0.0% sample leakage. |
| **Nested Consequence Estimators** | **Fully Implemented** | [`src/consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/consequence_model.py#L54-L111) | [`tests/test_consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_consequence_model.py#L153-L177) | Fits class-weighted `LogisticRegression` on Model A (Static), Model B (Static+Input), and Model C (Static+Input+State). Standard scaling included. |
| **Paired Bootstrap Hypothesis Testing** | **Fully Implemented** | [`src/consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/consequence_model.py#L143-L189) | [`tests/test_consequence_model.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_consequence_model.py#L190-L205) | Non-parametric paired bootstrap ($B=200$ to $1000$) computing empirical 95% CIs and one-sided p-values: $p = \frac{1}{B}\sum \mathbb{I}(\Delta \le 0)$. |
| **5 Verification Scheduling Policies** | **Fully Implemented** | [`src/policy_evaluation.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/policy_evaluation.py#L69-L256) | [`tests/test_policy_constraints.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/tests/test_policy_constraints.py#L78-L163) | Uniform Random, Static Layer Priority, Input Margin Priority, Static+Input Threshold, State-Conditioned Threshold. Evaluated on identical test records. |
| **Conservative Validation Calibration** | **Fully Implemented** | [`src/policy_evaluation.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/policy_evaluation.py#L242-L253) | [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json) | Calibrates $\tau^*$ targeting $0.80 \times \gamma$ on validation split. Yields $R_{\text{test}} = 20.00\%$ at $\gamma = 0.20$. |
| **Exact Counts & Wilson Score CIs** | **Fully Implemented** | [`src/policy_evaluation.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/src/policy_evaluation.py#L106-L133) | [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json) | Reports exact numerators/denominators ($n/10$ harm, $N/300$ candidates) and Wilson 95% score confidence intervals. |
| **Live Web Demonstration Dashboard** | **Fully Implemented** | [`dashboard.html`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/dashboard.html), [`main.py`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/main.py#L148) | Live on `http://localhost:8000/` | Interactive 32-bit floating-point bit manipulator, Pareto frontier curve, executive summary cards. |
| **Hardware-Accurate Physical Fault Injection** | **Not Implemented (Software Only)** | N/A | N/A | Faults are simulated via software bitwise XOR in PyTorch tensors. No physical DRAM/SRAM radiation, voltage droop, or laser fault injection. |
| **Real-Time Runtime Protection Engine** | **Not Implemented (Offline Simulation)** | N/A | N/A | Schedulers are evaluated post-hoc on pre-computed feature tables. No on-chip memory controller RTL or C++/CUDA runtime hook is implemented. |
| **Alternative Model Architectures (VGG, ViT)** | **Not Implemented (Proposed Only)** | N/A | N/A | Evaluated exclusively on ResNet-18. Architectural generalization remains proposed future work. |
| **Multi-Bit Upsets (MCUs) & Bursts** | **Not Implemented (Single Bit Only)** | N/A | N/A | Injects exactly 1 bit flip per sample/layer. Burst faults and multi-cell upsets are not simulated. |

---

## 2. Categorization of Project Claims

### Category A: Verified Scientific Facts (Grounded in Code and Data)
1. **Clean Baseline Accuracy:** On 500 genuine photographic CIFAR-10 test samples, the adapted ResNet-18 achieves **$94.60\%$ clean classification accuracy** ($473 / 500$). Mean top-1 confidence is $0.9828$, and top-1/top-2 margin is $0.9694$.
2. **Bit-Level Consequence Asymmetry:** Across 2,000 controlled bit flips on genuine CIFAR-10 images:
   - Exponent bit flips ($b_{23} \dots b_{30}$) accounted for **$100.0\%$ of all harmful events** ($39 / 677 = 5.76\%$ harm rate).
   - Sign bit flips ($b_{31}$) caused **$0.00\%$ harm** ($0 / 664$).
   - Mantissa bit flips ($b_0 \dots b_{22}$) caused **$0.00\%$ harm** ($0 / 659$).
3. **Layer Vulnerability Asymmetry:** Vulnerability varies substantially across stages:
   - `layer1`: $18 / 507 = 3.55\%$
   - `layer2`: $5 / 490 = 1.02\%$
   - `layer3`: $4 / 512 = 0.78\%$
   - `layer4`: $12 / 491 = 2.44\%$
4. **Hypothesis 1 Failure to Reject:** In the realistic pre-fault setting without bit-index leakage, static features achieve an AUROC of $0.7897$. Adding execution state yields $\Delta\text{AUROC} = -0.0224$ ($95\%\text{ CI}: [-0.0901, +0.0531]$, $p = 0.750$). The global predictive null hypothesis $\mathcal{H}_{0, \text{pred}}$ cannot be rejected on the held-out test split.
5. **Operating-Point Policy Feasibility at $\gamma = 0.20$:** At $\gamma = 0.20$, the conservative validation-calibrated policy verifies $185 / 300$ candidates ($61.67\%$ cost) with $2 / 10$ unverified harmful events ($20.00\%$ test harm, $95\%$ Wilson CI: $[0.0567, 0.5098]$), strictly satisfying $R \le 0.20$.
6. **Matching-Harm Cost Reduction vs Uniform Random:** At the matching empirical residual harm level of $R = 20.00\%$, Uniform Random requires verifying $77.67\%$ of candidates ($233 / 300$), whereas the proposed policy requires $61.67\%$ ($185 / 300$), delivering a verified reduction of **$16.00$ percentage points ($20.6\%$ relative savings)**.

### Category B: Reported but Unverified or Approximate Claims
1. **"Up to 70% FLOPs Savings during Downstream Forward":**
   - *Audit Finding:* While mathematical equivalence of `forward_downstream` is exact ($\Delta = 0.0$), the $70\%$ figure is an architectural estimation based on skipping stem and layers 1–3 for `layer4` injections ($\approx 75\%$ theoretical layer FLOPs). Across all 4 layers sampled uniformly, average theoretical FLOPs saved is $(0\% + 25\% + 50\% + 75\%) / 4 = 37.5\%$. No hardware profiling (e.g. NVIDIA Nsight, PyTorch Profiler) or wall-clock latency benchmarking was conducted to measure real execution time savings.
2. **"Historical Experiments 0–5":**
   - *Audit Finding:* Exploratory notebooks 0–5 and an exploratory CSV referenced in early documentation are absent from the workspace. As documented in [`docs/DECISIONS_AND_FAILURES.md`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/docs/DECISIONS_AND_FAILURES.md) (Decision 001), these past numbers are treated as unverified historical observations.

### Category C: Unsupported or Methodologically Infeasible Claims
1. **Policy Feasibility for Tighter Budgets ($\gamma \in \{0.01, 0.05, 0.10, 0.15\}$):**
   - *Audit Finding:* The proposed state-conditioned policy is **infeasible** (violates the constraint) for all target budgets below $0.20$. For $\gamma = 0.01, 0.05, 0.10, 0.15$, test residual harm remains $20.00\% > \gamma$. Any paper describing the proposed policy as satisfying constraints for $\gamma < 0.20$ would be factually incorrect.
2. **Equi-Safety Comparison vs Baseline at $\gamma = 0.20$:**
   - *Audit Finding:* At target $\gamma = 0.20$, the baseline `static_plus_input` policy achieved test harm of $10.00\%$ ($1 / 10$ unverified) at $71.67\%$ cost, while the proposed policy achieved test harm of $20.00\%$ ($2 / 10$ unverified) at $61.67\%$ cost. While both satisfy $R \le 0.20$, comparing a $10\%$ harm policy against a $20\%$ harm policy conflates safety slack with efficiency. The proposed policy allowed twice as much residual harm.
3. **Physical Memory Fault Protection:**
   - *Audit Finding:* The project tests PyTorch tensors in GPU memory via software XOR bit-flipping. Claims that this constitutes physical DRAM/SRAM validation or protection against physical radiation or voltage droop are unsupported.
4. **Real-Time Runtime Protection:**
   - *Audit Finding:* The decision mechanism is evaluated offline on pre-extracted feature tables. Extracting activation summary statistics ($L_2$ norm, variance, sparsity, max, saturation) in PyTorch during live inference incurs non-trivial memory read passes and compute overhead that was not profiled or shown to be negligible in real-time execution.

---

## 3. Detailed Audit of Critical Methodological Issues

### 3.1 Dataset Validity & The Historical 11.40% Accuracy Finding
- **Historical Symptom:** Early logs referenced an $11.40\%$ clean accuracy baseline.
- **Root Cause Analysis:** Initial code prototypes instantiated an untrained `HookedResNet18` without pre-trained weights and fed it synthetic Gaussian noise tensors. For a 10-class problem, random guessing yields $\approx 10\%$, and finite 500-sample variance produced $11.40\%$.
- **Resolution & Current Evidence:**
  - `models/resnet18_cifar10.pth` (44.7 MB, SHA256: `F656242526B567DBD46857276ACBCFCB4EE74A7F8A7AE5E56557B7E8FA5D914A`) was ingested from Hugging Face (`edadaltocg/resnet18_cifar10`).
  - `data/cifar10_test.parquet` (23.9 MB, SHA256: `841389E6F2D64F28BF17310E430AEBAC20EC3BA611A3C5E231DC93C645CE84DE`) contains 10,000 authentic CIFAR-10 test images.
  - Evaluating 500 genuine photographic images yields exactly **$94.60\%$ clean accuracy** ($473 / 500$). This eliminates untrained network artifacts.
  - A corrupted download artifact (`data/cifar-10-python.tar.gz`, 640 KB) remains in `data/`, but is safely ignored by `get_dataset()` in favor of the complete parquet file.

### 3.2 The Historical 23.08% Residual Harm & Constraint Feasibility
- **Historical Symptom:** Early benchmark runs recorded state-conditioned test residual harm of $23.08\%$, which violated the target constraint $\gamma = 0.20$.
- **Root Cause Analysis:**
  - In a split where the test set contained 13 harmful events, 3 events were left unverified ($3 / 13 = 23.0769\% \approx 23.08\%$). The uncalibrated threshold rule picked a threshold on validation that was slightly too loose, overshooting the test bound due to finite-sample variation.
- **Resolution & Mathematical Consequence:**
  - In `src/policy_evaluation.py` (line 243), conservative calibration was introduced:
    $$\tau^* = \max \Big\{\tau : R_{\text{val}}(\pi_\tau) \le 0.80 \times \gamma\Big\}$$
  - In the current 2,000-injection benchmark, the validation split has only ~6 harmful events. For $\gamma = 0.20$, the conservative target is $0.20 \times 0.80 = 0.16$. Since $1/6 \approx 16.7\% > 0.16$, the calibration algorithm is forced to mitigate $100\%$ of validation harmful events to reach $\le 0.16$.
  - Consequently, the calibrated threshold is set to the minimum predicted risk score among all validation harmful events: $\tau^* = 0.38375858$.
  - For tighter targets ($\gamma \in \{0.01, 0.05, 0.10, 0.15\}$), conservative targets ($0.008, 0.04, 0.08, 0.12$) also require mitigating $100\%$ of validation harmful events, collapsing the threshold to the identical value $\tau^* = 0.38375858$.
  - When evaluated on the held-out test split (which contains 10 harmful events), exactly 2 harmful events fall below $0.38375858$, resulting in $R_{\text{test}} = 2 / 10 = 20.00\%$.
  - **Verdict:** Conservative calibration successfully brought test harm down from $23.08\%$ to $20.00\%$, satisfying $\gamma \le 0.20$. However, it cannot satisfy $\gamma < 0.20$ without a much larger validation dataset.

### 3.3 Static Feature Bit-Index Leakage & Baseline AUROC
- **Historical Symptom:** Prototype consequence estimators reported near-perfect static AUROC ($\approx 0.99$).
- **Root Cause Analysis:** `STATIC_FEATURE_NAMES` previously included `is_exponent_bit` and `bit_pos`. In an operational hardware scheduler, verification decisions are made *before* or *during* execution; the scheduler cannot know in advance which bit within a 32-bit float will be struck by a cosmic ray. Because exponent bits cause 100% of all harm, including `is_exponent_bit` leaked the ground-truth label directly into the baseline feature set.
- **Resolution & Current Evidence:**
  - `STATIC_FEATURE_NAMES` was restructured in `src/feature_extraction.py` to contain only compile-time structural attributes: `layer_depth_index`, `layer_parameter_count`, `tensor_element_count`, and `weight_frobenius_norm`.
  - Non-leaked static AUROC is **$0.7897$** (realistic and non-trivial).
  - Diagnostic bit features (`is_exponent_bit`, `is_sign_bit`, `is_mantissa_bit`, `bit_pos`) were segregated to post-fault ECC telemetry analysis.

### 3.4 Discrepancy in Harm Metric Threshold Definitions
- **Audit Finding:**
  - In `PROJECT_MASTER_DOCUMENT.md` (line 156), composite harm is documented as:
    $$Y = \mathbb{I}(\Delta\hat{y} = 1 \;\lor\; \mathcal{N}_{\text{nonfinite}} = 1 \;\lor\; D_{\text{rel}} \ge 0.50)$$
  - In `src/outcome_metrics.py` (lines 97–98, 123) and `configs/baseline.yaml` (lines 48–49), composite harm is implemented as:
    $$Y = \mathbb{I}(\Delta\hat{y} = 1 \;\lor\; \mathcal{N}_{\text{nonfinite}} = 1 \;\lor\; D_\infty \ge 2.0 \;\lor\; D_{\text{rel}} \ge 0.20)$$
  - In `docs/RESEARCH_REPORT.md` (line 70), the formula matches the source code ($D_\infty \ge 2.0 \lor D_{\text{rel}} \ge 0.20$).
  - **Scientific Consequence:** The master document text has an outdated threshold ($0.50$ instead of $0.20$, omitting $D_\infty \ge 2.0$). In all 2,000 experimental injections, the code implementation ($D_\infty \ge 2.0 \lor D_{\text{rel}} \ge 0.20$) was used. Academic papers must cite the exact formula implemented in code.

### 3.5 Stratified Sampling vs Physical Memory Fault Assumptions
- **Audit Finding:**
  - In `experiments/run_experiment.py` (line 176), fault sampling uses `strategy="stratified"`.
  - This assigns equal probability ($1/3 \approx 33.3\%$) to selecting a sign, exponent, or mantissa bit.
  - In physical hardware memory (SRAM/DRAM), thermal noise and particle strikes flip bits uniformly at random across the 32 bits of an FP32 word:
    * Exponent bits ($8$ bits): $8 / 32 = 25.0\%$
    * Mantissa bits ($23$ bits): $23 / 32 = 71.875\%$
    * Sign bit ($1$ bit): $1 / 32 = 3.125\%$
  - **Scientific Consequence:** Stratified sampling over-represents exponent bits ($33.3\%$ vs $25.0\%$) and sign bits ($33.3\%$ vs $3.125\%$), while under-representing mantissa bits ($33.3\%$ vs $71.875\%$). Because exponent bits cause 100% of harm, the measured overall harm rate ($1.95\%$) is higher than would be observed under uniform physical memory fault injection ($\approx 1.44\%$). This must be stated explicitly as an experimental design choice in the research paper.
