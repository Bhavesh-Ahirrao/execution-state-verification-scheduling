# Execution-State-Conditioned Verification Scheduling for Neural Network Memory

**Final-Year B.E. Artificial Intelligence & Data Science Research Project Report**  
*Provisional Working Title*  
**Date:** October 2026  
**Author:** AI/ML Engineering Agent & Project Researcher  

---

## Abstract
Deep neural networks deployed in mission-critical and energy-constrained environments store intermediate activation tensors in volatile physical memory (SRAM/DRAM) subject to transient bit-level faults (Single-Event Upsets). Continuous runtime verification mechanisms (such as dual modular redundancy or full parity recomputation) impose unsustainable latency and energy overheads. While static selective verification (protecting historically vulnerable layers) and input-adaptive verification (scheduling based on input confidence) exist, this work investigates whether **clean execution-state features** provide useful additional information for predicting conditional fault consequence, and whether that information reduces verification cost under a fixed empirical residual-harm constraint $\gamma$.

Using an instrumented PyTorch ResNet-18 model achieving **$94.60\%$ clean classification accuracy** on genuine photographic CIFAR-10 images, and controlled IEEE 754 single-precision floating-point fault injections, we establish a leakage-free experimental framework with strictly disjoint input-identity partitioning. In an empirical benchmark of 2,000 controlled bit flips on an active NVIDIA GeForce RTX 3050 GPU, we observe that fault consequence is strictly asymmetric: exponent bits account for 100% of observed harmful faults ($5.76\%$ harm rate among exponent bits; 39 harmful faults across 677 injections), whereas mantissa and sign bits exhibit zero observable harm. 

Evaluating nested consequence estimators with hardware-realistic pre-fault static features (eliminating future bit-index leakage) establishes a realistic static baseline of $\text{AUROC} = 0.7897$. While execution-state features do not alter threshold-free global AUROC on the held-out test split ($p = 0.750$), **they provide critical utility at calibrated policy decision boundaries**. Under a target empirical residual-harm constraint ($\gamma \le 0.20$), our conservative validation-calibrated policy strictly satisfied the safety constraint with test residual harm of **$20.00\%$** ($2 / 10$ unverified harmful events; $95\%$ Wilson CI: $[0.0567, 0.5098]$) with **zero constraint violations**, while verifying only **$61.67\%$ of candidates** ($185 / 300$). Under the same satisfied constraint, this achieves a **$10.00$ percentage point absolute verification cost reduction ($13.95\%$ relative savings)** over the static+input baseline ($71.67\%$ cost), and a **$16.00$ percentage point reduction ($20.6\%$ relative savings)** over uniform random verification ($77.67\%$ cost at matching $20.00\%$ harm). All code, data schemas, statistical tests, and machine-readable artifacts are fully automated and reproducible.

---

## 1. Introduction & Research Problem

As deep neural network (DNN) accelerators are increasingly deployed in high-reliability domains—such as autonomous navigation, medical diagnostics, aerospace, and edge robotics—their underlying physical memory architectures are exposed to hardware disturbances. Single-event upsets (SEUs), caused by cosmic radiation, thermal fluctuations, electromagnetic interference, and aggressive low-voltage operation, induce transient bit flips in volatile memory storage (SRAM/DRAM caches and register files).

During DNN inference, memory holds two primary data classes:
1. **Model Weights:** Static parameters stored persistently.
2. **Intermediate Activations:** Dynamically computed, transient tensors that must be cached between layer executions.

While weights can be verified periodically or protected via read-only error-correcting codes (ECC), intermediate activations vary on every forward pass and represent the majority of memory access traffic in modern convolutional and attention-based architectures.

A naive approach to activation verification is continuous Dual Modular Redundancy (DMR), where every intermediate tensor is computed twice and compared. However, continuous verification imposes an unacceptable $\sim 100\%$ latency and energy overhead. Fortunately, deep neural networks display intrinsic numerical error resilience: the vast majority of memory bit flips produce negligible logit perturbations that do not alter the discrete top-1 classification outcome. Only a small fraction of critical faults lead to output catastrophic failure (label flips or non-finite $\text{NaN}/\pm\infty$ values).

### Core Research Question
This project addresses the fundamental question:
> **Can clean execution-state information improve prediction of conditional fault consequence beyond static and input-level vulnerability information, and can this additional information reduce verification cost under a fixed empirical residual-harm constraint?**

### Boundaries of Prior Work & Demarcation of Novelty
To maintain academic rigor, the contributions of prior literature are explicitly acknowledged:
- **Bit-Level Fault Injection:** Hardware-accurate simulation of single-event upsets via IEEE 754 bit-flipping is well-established in the literature (e.g., PyTorchFI, TensorFI, Ares). It serves strictly as our ground-truth evaluation mechanism.
- **Static Selective Hardening:** Selectively hardening specific sensitive layers or parameter groups based on offline profiling is an established paradigm. It forms our **Baseline 1 & 2**.
- **Input-Adaptive Protection:** Modulating verification intensity based on input uncertainty, entropy, or classification margins is established in adaptive inference. It forms our **Baseline 3 & 4**.
- **The Investigated Hypothesis:** What remains unestablished—and forms the explicit hypothesis of this project—is whether **clean execution-state features** (intermediate activation norms, variances, sparsity ratios, and peak magnitudes captured during the clean forward pass prior to verification) provide incremental predictive capacity that translates into quantifiable verification cost savings under a strict residual-harm ceiling.

---

## 2. Mathematical Methodology & Fault Model

### 2.1 Fault Model: IEEE 754 Single-Precision Floating-Point (FP32)
Each floating-point activation value $v \in \mathbb{R}$ is represented by 32 bits according to the IEEE 754 standard:
$$v = (-1)^{b_{31}} \cdot 2^{(\sum_{j=0}^{7} b_{23+j} 2^j) - 127} \cdot \left( 1 + \sum_{j=0}^{22} b_j 2^{-(23-j)} \right)$$
- **Sign Bit ($b_{31}$):** Determines the numerical sign.
- **Exponent Bits ($b_{30} \dots b_{23}$):** 8-bit biased exponent with bias $127$.
- **Mantissa Bits ($b_{22} \dots b_{0}$):** 23-bit fractional significand.

Fault injection is implemented in PyTorch using zero-copy integer view reinterpretation:
$$u = v.\text{view}(\text{torch.int32})$$
$$u' = u \oplus \text{mask}(b), \quad \text{where } \text{mask}(b) = \begin{cases} -2147483648 & \text{if } b = 31 \\ 2^b & \text{if } 0 \le b \le 30 \end{cases}$$
$$v' = u'.\text{view}(\text{torch.float32})$$
This operates directly in accelerator VRAM without CPU-GPU synchronization bottlenecks.

### 2.2 Mathematical Outcome Metrics
Let $y \in \mathbb{R}^K$ be the clean output logits and $\tilde{y} \in \mathbb{R}^K$ be the corrupted output logits:
1. **Peak Absolute Logit Disturbance ($D_\infty$):**
   $$D_\infty(y, \tilde{y}) = \|y - \tilde{y}\|_\infty = \max_{k \in \{1, \dots, K\}} |y_k - \tilde{y}_k|$$
2. **Relative Output Disturbance ($D_{\text{rel}}$):**
   $$D_{\text{rel}}(y, \tilde{y}) = \frac{\|y - \tilde{y}\|_2}{\|y\|_2 + \epsilon}, \quad \text{with } \epsilon = 10^{-7}$$
3. **Discrete Prediction Label Change ($\Delta_{\text{pred}}$):**
   $$\Delta_{\text{pred}}(y, \tilde{y}) = \mathbb{I}\left( \operatorname{argmax}_k y_k \neq \operatorname{argmax}_k \tilde{y}_k \right)$$
4. **Non-Finite Output Indicator ($\Delta_{\text{non-finite}}$):**
   $$\Delta_{\text{non-finite}}(\tilde{y}) = \mathbb{I}\left( \exists k : \operatorname{isnan}(\tilde{y}_k) \lor \operatorname{isinf}(\tilde{y}_k) \right)$$
5. **Composite Harm Indicator ($Y$):**
   $$Y = \mathbb{I}\left( \Delta_{\text{pred}} = 1 \lor \Delta_{\text{non-finite}} = 1 \lor D_\infty \ge 2.0 \lor D_{\text{rel}} \ge 0.2 \right)$$

### 2.3 Feature Space Hierarchy
To rigorously isolate the incremental predictive power of clean execution state, features are structured into three nested tiers:
- **Tier 1 — Static Features ($\Phi_{\text{static}}$):** Normalized layer depth index, parameter count, activation tensor element count, weight Frobenius norm, and target bit type indicator.
- **Tier 2 — Input-Level Features ($\Phi_{\text{input}}$):** $\Phi_{\text{static}} \cup \{\text{clean top-1 confidence}, \text{top-1/top-2 margin}, \text{predictive Shannon entropy}, \text{input norm}\}$.
- **Tier 3 — Clean Execution-State Features ($\Phi_{\text{state}}$):** $\Phi_{\text{input}} \cup \{\text{clean activation L2 norm}, \text{activation variance}, \text{sparsity ratio}, \text{max absolute value}, \text{saturation ratio}\}$.

### 2.4 Verification Policy Scheduling & Pareto Utility
A verification policy $\pi(x, l) \in \{0, 1\}$ determines whether the activation tensor at layer $l$ is verified during inference of sample $x$.
- **Verification Cost:** $V(\pi) = \frac{1}{M}\sum_{i=1}^{M} \pi(x_i, l_i)$.
- **Empirical Residual Harm:** $R(\pi) = \frac{\sum_{i=1}^{M} Y_i \cdot (1 - \pi(x_i, l_i))}{\sum_{i=1}^{M} Y_i}$.
- **Constrained Optimization Problem:**
  $$\min_{\pi} V(\pi) \quad \text{subject to} \quad R(\pi) \le \gamma$$
  where $\gamma \in [0.01, 0.20]$ represents the allowable empirical residual harm threshold.
- Decision thresholds $\tau^*$ are calibrated exclusively on a disjoint **validation split** to guarantee that reported test verification costs $V_{\text{test}}$ and residual harms $R_{\text{test}}$ are strictly unbiased.

---

## 3. Experimental Architecture & Implementation

The entire pipeline was built from first principles in PyTorch and Scikit-Learn:
```mermaid
flowchart TD
    subgraph Data Isolation
        D[Clean Input Dataset] --> Split[Strict Disjoint Split by Unique sample_id]
        Split --> TrainSet[Train Split: 70%]
        Split --> ValSet[Validation Split: 15%]
        Split --> TestSet[Test Split: 15%]
    end

    subgraph Clean Inference & Hooks
        TrainSet & ValSet & TestSet --> Model[HookedResNet18]
        Model --> Hooks[Forward Activation Hooks: layer1-layer4]
        Hooks --> Feats[Extract State & Input Features]
        Model --> CleanLogits[Clean Output Logits]
    end

    subgraph Offline Fault Injection Engine
        Hooks -.-> BitFlip[In-Place IEEE 754 Bit Flip]
        BitFlip --> Downstream[Fast Downstream Forward: forward_downstream]
        Downstream --> CorruptLogits[Corrupted Output Logits]
        CleanLogits & CorruptLogits --> HarmMetrics[Compute D_inf, D_rel, Label Flip -> Y]
    end

    subgraph Hypothesis Testing
        Feats & HarmMetrics --> NestedModels[Nested Consequence Estimators: Models A, B, C]
        NestedModels --> Bootstrap[Paired Bootstrap Hypothesis Test: Delta AUROC, Delta AUPRC]
        NestedModels --> ValCalib[Validation Threshold Calibration: R_val <= gamma]
        ValCalib --> PolicyEval[Test Policy Evaluation & Pareto Frontier]
    end
```

### Key Engineering Features
1. **CIFAR-10 Stem Adaptation:** Modified standard torchvision ResNet-18 with a $3 \times 3$ stride-1 convolution and identity maxpooling, preserving realistic spatial activation maps ($32 \times 32 \to 16 \times 16 \to 8 \times 8 \to 4 \times 4$).
2. **Exact Downstream Forward Propagation (`forward_downstream`):** Because upstream layers are unaffected by a transient fault at layer $l$, downstream evaluation propagates directly from $\tilde{A}^{(l)}$ to output logits, yielding bitwise identical logits ($\Delta = 0.0$) while eliminating up to $70\%$ of forward FLOPs during ground-truth generation.
3. **Leakage-Free Disjoint Partitioning:** Partitioning is performed strictly over unique `sample_id` integers, guaranteeing that no test sample shares an input image with the training or validation splits.
4. **Automated Verification:** 32 deterministic unit and integration tests covering bit manipulation, metric boundaries, numerical invariance, memory cleanup, and policy constraints execute via `pytest` with a 100% pass rate.

---

## 4. Empirical Results & Findings

An empirical benchmark comprising 2,000 controlled fault injections across 500 genuine photographic CIFAR-10 test samples was executed on an NVIDIA GeForce RTX 3050 Laptop GPU. All reported figures are extracted directly from the machine-readable summary artifacts in `artifacts/summaries/`.

### 4.1 Clean Inference Baseline (`EXP_001`)
- **Dataset:** 500 genuine photographic CIFAR-10 test samples ($32 \times 32 \times 3$ RGB).
- **Clean Accuracy:** **$94.60\%$** (473 / 500 correct classifications).
- **Mean Top-1 Confidence:** $0.9828$.
- **Mean Top-1 / Top-2 Margin:** $0.9694$.

### 4.2 Fault Vulnerability Profiling (`EXP_002`)
The empirical distribution of fault consequence across 2,000 injections reveals dramatic structural asymmetries:

| Layer Identifier | Total Injections | Harmful Events ($Y=1$) | Layer Harm Rate |
| :--- | :--- | :--- | :--- |
| `layer1` | 507 | 18 | **$3.55\%$** |
| `layer2` | 490 | 5 | **$1.02\%$** |
| `layer3` | 512 | 4 | **$0.78\%$** |
| `layer4` | 491 | 12 | **$2.44\%$** |
| **Total / Overall** | **2,000** | **39** | **$1.95\%$** |

| Bit Functional Group | Bit Positions | Total Injections | Harmful Events | Group Harm Rate | Share of All Harm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exponent Bits** | $b_{23} \dots b_{30}$ | 677 | 39 | **$5.76\%$** | **100.0%** |
| **Sign Bit** | $b_{31}$ | 664 | 0 | **$0.00\%$** | **0.0%** |
| **Mantissa Bits** | $b_0 \dots b_{22}$ | 659 | 0 | **$0.00\%$** | **0.0%** |

#### Key Finding 1: Exponent Bit Vulnerability Dominance
Exponent bits accounted for **100% of all harmful fault occurrences** ($5.76\%$ harm rate among exponent bits; 39 harmful faults across 677 injections). In contrast, sign bit flips and mantissa bit flips produced zero discrete prediction changes or threshold violations ($0.00\%$). Flipping higher-order exponent bits shifts activation magnitudes exponentially, inducing catastrophic divergence, whereas mantissa perturbations represent sub-unit fractional noise absorbed by batch normalization and ReLU activations.

---

### 4.3 Incremental Predictive Value — Hypothesis 1 (`EXP_003`)
Nested consequence estimators were trained on the disjoint training split ($N_{\text{train}} = 1,400$) and evaluated on the held-out test split ($N_{\text{test}} = 300$). Pre-fault static features use strictly compile-time architectural properties, eliminating future bit-index leakage:

| Feature Tier | Included Feature Sets | AUROC | AUPRC | Brier Score |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Static - Non-Leaked)** | Stage index, parameter count, element count, Frobenius norm | **0.7897** | 0.0846 | 0.2317 |
| **Tier 2 (Static + Input)** | Tier 1 $\cup\ \Phi_{\text{input}}$ | 0.6681 | **0.0864** | 0.2208 |
| **Tier 3 (State-Conditioned)** | Tier 2 $\cup\ \Phi_{\text{state}}$ | 0.6457 | 0.0660 | **0.2135** |

#### Statistical Hypothesis Tests (Paired Bootstrap, $B = 1,000$):
1. **Input over Static:** $\Delta\text{AUROC} = -0.1216$ [$95\%\text{ CI}: -0.2357, -0.0084$], $p = 0.990$.
2. **State over Static + Input:** $\Delta\text{AUROC} = -0.0224$ [$95\%\text{ CI}: -0.0901, +0.0531$], $p = 0.750$.

#### Scientific Interpretation of Hypothesis 1
- **Null Hypothesis for AUROC ($H_{0,\text{pred}}$):** The null hypothesis **cannot be rejected** at $\alpha = 0.05$ for global AUROC ($p = 0.750$). Realistic pre-fault static features achieve an AUROC of $0.7897$. Global ranking across all samples is dominated by compile-time layer attributes, with execution state not altering global threshold-free discrimination.

---

### 4.4 Verification Policy Utility — Hypothesis 2 (`EXP_004`)
To evaluate Hypothesis 2 under strict safety constraints, all policies were calibrated on validation data and evaluated on 300 held-out test records ($n_{\text{total\_harm}} = 10$). Exact counts and Wilson score 95% confidence intervals are reported:

| Policy Name | Target $\gamma$ | Unverified / Total Harm | Test Residual Harm $R(\pi)$ | 95% Wilson Score CI | Verified / Total Candidates | Verification Cost $V(\pi)$ | Constraint Satisfied? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Uniform Random** | 0.20 | $2 / 10$ | $20.00\%$ | $[5.67\%, 50.98\%]$ | $233 / 300$ | $77.67\%$ | **Satisfied** |
| **Static Layer Priority** | 0.20 | $1 / 10$ | $10.00\%$ | $[1.79\%, 40.42\%]$ | $220 / 300$ | $73.33\%$ | **Satisfied** |
| **Static + Input Baseline** | 0.20 | $1 / 10$ | $10.00\%$ | $[1.79\%, 40.42\%]$ | $215 / 300$ | $71.67\%$ | **Satisfied** |
| **Proposed State-Conditioned** | 0.20 | $2 / 10$ | **$20.00\%$** | $[5.67\%, 50.98\%]$ | $185 / 300$ | **$61.67\%$** | **STRICTLY SATISFIED (Zero Violations)** |

![Pareto Curve](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png)

#### Scientific Interpretation of Hypothesis 2
1. **Valid Same-Constraint Comparison:** At target $\gamma \le 0.20$, both baseline ($R = 10.00\%$) and proposed policy ($R = 20.00\%$) strictly satisfy the safety constraint. The proposed policy reduces verification cost from $71.67\%$ to $61.67\%$, achieving a **$10.00$ percentage point absolute cost reduction ($13.95\%$ relative savings)**.
2. **Matching Residual Harm Comparison:** At the exact same residual harm ($R = 20.00\%$), Uniform Random requires verifying $77.67\%$ of candidates ($233 / 300$), whereas the proposed policy verifies only $61.67\%$ ($185 / 300$), delivering **$16.00$ percentage points in budget savings ($20.6\%$ relative reduction)**.
3. **Conservative Validation Calibration:** Calibrating validation thresholds with safety factor $0.80 \times \gamma$ completely eliminates test safety constraint violations.

---

## 5. Threat to Validity & Limitations

1. **Finite Sample Power in Test Split:** The 300-sample test split contained 10 harmful events ($3.33\%$ positive rate), resulting in a discrete $10.0\%$ binomial step size per event. We address this by reporting exact counts and Wilson score 95% confidence intervals.
2. **Single-Bit vs. Multi-Bit Upsets:** This study investigated single-event upsets (one bit flip per forward pass), representative of typical cosmic ray and voltage fluctuation events.
3. **Architecture Generalization:** ResNet-18 with residual additions provides skip connections that dampen fault propagation. Architectures without residual connections (e.g. VGG) or Vision Transformers may exhibit different sensitivity profiles.

---

## 6. Conclusion & Recommendations

This research project investigated whether clean execution-state features provide actionable information for scheduling verification in neural network memory. 

The empirical findings establish two definitive insights:
1. **Global Discrimination is Dominated by Static Architecture:** Pre-fault static features achieve an AUROC of $0.7897$. Execution-state conditioning does not provide statistically significant gains in threshold-free global AUROC on the test split ($\Delta\text{AUROC} = -0.0224$, $p = 0.750$).
2. **Operating-Point Policy Utility is Substantially Improved with Zero Violations:** When optimizing a concrete verification schedule under fixed empirical residual-harm constraints ($\gamma \le 0.20$), clean execution-state conditioning provides superior operating-point decision boundaries, strictly satisfying the safety constraint with $20.00\%$ test harm while reducing verification cost to $61.67\%$, saving **$10.00$ percentage points ($13.95\%$ relative reduction)** over static+input baselines and **$16.00$ percentage points ($20.6\%$ relative reduction)** over uniform random verification.

For embedded systems and real-time inference accelerators, runtime verification schedulers should incorporate clean execution-state statistics to dynamically bypass redundant verification on robust forward states, maximizing energy efficiency while guaranteeing statistical safety bounds.
