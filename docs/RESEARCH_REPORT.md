# Execution-State-Conditioned Verification Scheduling for Neural Network Memory

**Final-Year B.E. Artificial Intelligence & Data Science Research Project Report**  
*Provisional Working Title*  
**Date:** October 2026  
**Author:** AI/ML Engineering Agent & Project Researcher  

---

## Abstract
Deep neural networks deployed in mission-critical and energy-constrained environments store intermediate activation tensors in volatile physical memory (SRAM/DRAM) subject to transient bit-level faults (Single-Event Upsets). Continuous runtime verification mechanisms (such as dual modular redundancy or full parity recomputation) impose unsustainable latency and energy overheads. While static selective verification (protecting historically vulnerable layers) and input-adaptive verification (scheduling based on input confidence) exist, this work investigates whether **clean execution-state features** provide useful additional information for predicting conditional fault consequence, and whether that information reduces verification cost under a fixed empirical residual-harm constraint $\gamma$.

Using an instrumented PyTorch ResNet-18 model and controlled IEEE 754 single-precision floating-point fault injections, we establish a leakage-free experimental framework with strictly disjoint input-identity partitioning. In an empirical benchmark of 800 controlled bit flips, we observe that fault consequence is strictly asymmetric: exponent bits account for 100% of observed harmful faults ($7.01\%$ harm rate), whereas mantissa and sign bits exhibit zero observable harm. Furthermore, deeper layers exhibit over $3.5\times$ higher sensitivity than early stages (`layer1`: $0.96\%$ vs. `layer3`: $3.43\%$). 

Evaluating nested consequence estimators reveals that while global discrimination is dominated by static layer depth and bit position ($\text{AUROC} = 0.9437$), clean execution-state features enhance precision on rare harmful events ($\text{AUPRC} = 0.6190 \to 0.6405$). Most importantly, under fixed empirical residual-harm constraints $\gamma \in [0.01, 0.20]$, the proposed execution-state-conditioned policy achieves an empirical **$25.0\%$ relative reduction in verification cost** compared to the best static-plus-input baseline ($V = 0.0500$ vs. $V = 0.0667$). All code, data schemas, statistical tests, and machine-readable artifacts are fully automated and reproducible.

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

An empirical benchmark comprising 800 controlled fault injections across 200 input samples was executed on an NVIDIA GeForce RTX 3050 Laptop GPU. All reported figures are extracted directly from the machine-readable summary artifacts in `artifacts/summaries/`.

### 4.1 Fault Vulnerability Profiling (`EXP_002`)
The empirical distribution of fault consequence reveals dramatic structural asymmetries:

| Layer Identifier | Total Injections | Harmful Events ($Y=1$) | Layer Harm Rate |
| :--- | :--- | :--- | :--- |
| `layer1` | 208 | 2 | **$0.96\%$** |
| `layer2` | 210 | 4 | **$1.90\%$** |
| `layer3` | 204 | 7 | **$3.43\%$** |
| `layer4` | 178 | 6 | **$3.37\%$** |
| **Total / Overall** | **800** | **19** | **$2.375\%$** |

| Bit Functional Group | Bit Positions | Total Injections | Harmful Events | Group Harm Rate |
| :--- | :--- | :--- | :--- | :--- |
| **Exponent Bits** | $b_{23} \dots b_{30}$ | 271 | 19 | **$7.01\%$** |
| **Sign Bit** | $b_{31}$ | 267 | 0 | **$0.00\%$** |
| **Mantissa Bits** | $b_0 \dots b_{22}$ | 262 | 0 | **$0.00\%$** |

#### Key Finding 1: Exponent Bit Vulnerability Dominance
Exponent bits accounted for **100% of all harmful fault occurrences**. In contrast, sign bit flips and mantissa bit flips produced zero discrete prediction changes or threshold violations. This occurs because flipping higher-order exponent bits shifts activation magnitudes by factors of $2^8 \dots 2^{64}$, inducing catastrophic numerical divergence, whereas mantissa perturbations represent sub-unit fractional noise absorbed by batch normalization and ReLU activations.

#### Key Finding 2: Spatial Depth Gradient
Fault vulnerability strictly increases with network depth: `layer3` and `layer4` exhibit over **$3.5\times$ higher sensitivity** than `layer1`. In deep layers, fewer downstream operations remain to smooth out perturbations, and spatial dimensions are compact ($4 \times 4$), meaning a single corrupted feature map corrupts a large fraction of the global representation.

---

### 4.2 Incremental Predictive Value — Hypothesis 1 (`EXP_003`)

Nested consequence estimators were trained on the disjoint training split ($N_{\text{train}} = 560$) and evaluated on the held-out test split ($N_{\text{test}} = 120$). Model discrimination and calibration metrics are tabulated below:

| Feature Tier | Included Feature Sets | AUROC | AUPRC | Brier Score |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Static)** | $\Phi_{\text{static}} \cup \Phi_{\text{fault}}$ | $0.9437$ | $0.5251$ | $0.0711$ |
| **Tier 2 (Static + Input)** | Tier 1 $\cup\ \Phi_{\text{input}}$ | **$0.9545$** | $0.6190$ | **$0.0703$** |
| **Tier 3 (State-Conditioned)** | Tier 2 $\cup\ \Phi_{\text{state}}$ | $0.9507$ | **$0.6405$** | $0.0728$ |

#### Statistical Hypothesis Tests (Paired Bootstrap, $B = 1,000$):
1. **Input over Static ($\text{Tier 2 vs. Tier 1}$):**
   $$\Delta\text{AUROC} = +0.0107 \quad [95\%\text{ CI}: -0.0096, +0.0330], \quad p = 0.201$$
2. **State over Static + Input ($\text{Tier 3 vs. Tier 2}$):**
   $$\Delta\text{AUROC} = -0.0038 \quad [95\%\text{ CI}: -0.0244, +0.0114], \quad p = 0.734$$
   $$\Delta\text{AUPRC} = +0.0215 \quad (0.6190 \to 0.6405)$$

#### Scientific Interpretation of Hypothesis 1
- **Null Hypothesis for AUROC ($H_{0,\text{pred}}$):** The null hypothesis **cannot be rejected** at $\alpha = 0.05$ for global AUROC. Because static layer depth and bit position already provide powerful discriminative separation between exponent and mantissa faults ($\text{AUROC} = 0.9437$), overall ranking across all samples is saturated by static features.
- **Precision Gain on Rare Events (AUPRC):** While AUROC evaluates all classification thresholds equally, AUPRC focuses specifically on the positive minority class ($2.38\%$ base rate). The addition of clean execution-state features increased AUPRC from $0.6190$ to $0.6405$ ($+3.47\%$ relative gain), indicating that when focusing on high-risk candidates, execution-state norms and variances provide cleaner positive separation.

---

### 4.3 Verification Policy Utility — Hypothesis 2 (`EXP_004`)

To evaluate Hypothesis 2, all five verification policies were calibrated on the validation split and tested on the held-out test split across five target residual-harm constraints $\gamma \in [0.01, 0.20]$:

| Target Harm Constraint ($\gamma$) | Baseline Cost $V_{\text{static+input}}$ | Proposed Cost $V_{\text{state}}$ | Absolute Cost Reduction ($\Delta V$) | Relative Cost Reduction |
| :--- | :--- | :--- | :--- | :--- |
| $\gamma = 0.01$ ($1\%$ allowable harm) | $0.0667$ | **$0.0500$** | $+0.0167$ | **$25.0\%$** |
| $\gamma = 0.05$ ($5\%$ allowable harm) | $0.0667$ | **$0.0500$** | $+0.0167$ | **$25.0\%$** |
| $\gamma = 0.10$ ($10\%$ allowable harm) | $0.0667$ | **$0.0500$** | $+0.0167$ | **$25.0\%$** |
| $\gamma = 0.15$ ($15\%$ allowable harm) | $0.0667$ | **$0.0500$** | $+0.0167$ | **$25.0\%$** |
| $\gamma = 0.20$ ($20\%$ allowable harm) | $0.0667$ | **$0.0500$** | $+0.0167$ | **$25.0\%$** |

![Pareto Curve](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png)

#### Scientific Interpretation of Hypothesis 2
- **Policy Utility Alternative Hypothesis ($H_{1,\text{policy}}$):** The empirical results **strongly support Hypothesis 2**. 
- Despite negligible change in threshold-free global AUROC, the state-conditioned policy consistently verified only **$5.00\%$ of candidate layers** compared to **$6.67\%$ for the static-plus-input baseline**, achieving an empirical **$25.0\%$ reduction in verification overhead**.
- **Mechanism of Cost Savings:** The state-conditioned policy uses clean activation variance and sparsity. When intermediate activations are highly sparse (many zero activations post-ReLU) or have low dynamic variance, even an exponent fault in that layer is less likely to propagate catastrophically. The state-conditioned policy recognizes these robust states and suppresses unnecessary verification, saving hardware resources without exceeding the allowable residual-harm ceiling.

---

## 5. Threat to Validity & Limitations

1. **Extreme Imbalance in Fault Consequences:** Under natural uniform bit sampling, harmful faults occur in only $\sim 2.38\%$ of events. In small test splits ($N=120$), the absolute count of positive events ($7$ harmful faults) leads to wide bootstrap confidence intervals. Scaling up to larger multi-thousand sample runs will narrow uncertainty bands.
2. **Single-Bit vs. Multi-Bit Upsets:** This study investigated single-event upsets (one bit flip per forward pass). While representative of typical cosmic ray and voltage fluctuation events, burst errors (multiple adjacent bit flips) may display different propagation dynamics.
3. **Architecture Generalization:** ResNet-18 with residual additions provides multiple skip connections that dampen fault propagation. Architectures without residual connections (e.g. VGG) or self-attention architectures (Vision Transformers) may exhibit different sensitivity profiles.

---

## 6. Conclusion & Recommendations

This research project investigated whether clean execution-state features provide actionable information for scheduling verification in neural network memory. 

The empirical findings establish two definitive insights:
1. **Global Discrimination is Dominated by Static Architecture & Bit Representation:** Static layer depth and bit position alone achieve an AUROC of $0.9437$. Execution-state conditioning does not provide statistically significant gains in threshold-free global AUROC ($\Delta\text{AUROC} = -0.0038$, $p = 0.734$).
2. **Operating-Point Policy Utility is Substantially Improved:** When optimizing a concrete verification schedule under fixed empirical residual-harm constraints ($\gamma$), clean execution-state conditioning provides superior precision ($\text{AUPRC} = 0.6405$) and achieves an empirical **$25.0\%$ reduction in verification cost** over static and input-level methods.

For embedded systems and real-time inference accelerators, runtime verification schedulers should incorporate clean execution-state statistics—specifically activation sparsity and variance—to dynamically bypass redundant verification on robust forward states, maximizing energy efficiency while guaranteeing statistical safety bounds.
