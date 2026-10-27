# Research Question & Theoretical Framework

**Provisional Project Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*

---

## 1. Primary Research Question

> **Can clean execution-state information improve prediction of conditional fault consequence beyond static and input-level vulnerability information, and can this additional information reduce verification cost under a fixed empirical residual-harm constraint?**

This is an empirical scientific hypothesis, not an established result. The goal of this research project is to provide a rigorous, reproducible, and methodologically sound test of this hypothesis.

---

## 2. Boundaries & Novelty Positioning

To maintain academic rigor and avoid exaggerated novelty claims, the boundaries of existing literature versus this project's hypothesis are explicitly demarcated:

| Mechanism / Concept | Literature Status | Is it claimed novel here? |
| :--- | :--- | :--- |
| **Bit-level fault injection** (IEEE 754 floating-point corruptions) | Well-established in hardware/software reliability literature (e.g., PyTorchFI, Ares, TensorFI). | **No.** Used strictly as experimental ground-truth. |
| **Static selective verification** (protecting specific layers or parameters based on offline sensitivity profiling) | Well-established in robust ML and fault-tolerant computing. | **No.** Serves as Baseline 1. |
| **Input-dependent protection** (adapting verification based on input entropy, margin, or confidence) | Established in adaptive inference and uncertainty estimation. | **No.** Serves as Baseline 2. |
| **Clean execution-state conditioning** (using runtime intermediate activation statistics prior to verification to predict conditional fault harm) | Proposed hypothesis under investigation. | **Yes, this is the core hypothesis under empirical test.** |

---

## 3. Mathematical Formulation of Hypotheses

Let $x \in \mathcal{X}$ be a clean input, and let $f(x)$ denote the clean inference forward pass through a deep neural network with $L$ layers.

Suppose a hypothetical physical fault occurs at layer $l \in \{1, \dots, L\}$, coordinate index $i$, targeting bit position $b \in \{0, \dots, 31\}$ of an intermediate activation tensor $A^{(l)}$. Let $\tilde{f}(x; l, i, b)$ denote the corrupted model output.

### 3.1 Fault Consequence Metric
Let $C(x, l, i, b)$ be a defined consequence metric measuring the deviation between clean logits $y = f(x)$ and corrupted logits $\tilde{y} = \tilde{f}(x; l, i, b)$.
A binary harmful-fault event indicator is defined as:
$$Y = \mathbb{I}\left( C(x, l, i, b) \ge \tau \right)$$
where $\tau$ is a predefined threshold (e.g., top-1 label flip $\text{argmax}(y) \neq \text{argmax}(\tilde{y})$ or logit disturbance $\|y - \tilde{y}\|_\infty \ge \delta$).

### 3.2 Feature Spaces
1. **Static features $\Phi_{\text{static}}(l)$:** Invariant properties of the layer/architecture (depth index, parameter count, tensor shape, weight norm).
2. **Input-level features $\Phi_{\text{input}}(x)$:** Properties computable from input $x$ or pre-layer clean predictions (input norm, clean top-1 confidence, clean top-1/top-2 margin, predictive entropy).
3. **Execution-state features $\Phi_{\text{state}}(x, l)$:** Clean runtime properties of the layer's activation tensor $A^{(l)}$ computed *prior* to verification (e.g., activation Frobenius/L2 norm, activation variance, activation sparsity ratio, saturation fraction, maximum absolute activation).

### 3.3 Hypotheses Under Test

#### Hypothesis 1: Incremental Predictive Value
- **Null Hypothesis ($H_{0, \text{pred}}$):** The addition of clean execution-state features $\Phi_{\text{state}}(x, l)$ yields no statistically significant improvement in predicting harmful fault consequence over a model trained purely on static and input-level features:
  $$\Delta \text{AUC}_{\text{ROC}}(\Phi_{\text{static}} \cup \Phi_{\text{input}} \cup \Phi_{\text{state}} \text{ vs } \Phi_{\text{static}} \cup \Phi_{\text{input}}) \le 0$$
- **Alternative Hypothesis ($H_{1, \text{pred}}$):** Clean execution-state features provide significant positive predictive value beyond static and input features:
  $$\Delta \text{AUC}_{\text{ROC}} > 0 \quad (\alpha = 0.05)$$

#### Hypothesis 2: Policy Utility Under Fixed Residual Harm
Let a verification policy $\pi(x, l) \in [0, 1]$ determine the probability or schedule of verifying layer $l$ during inference of input $x$.
- Verification cost is defined as $V(\pi) = \mathbb{E}_{x}[\sum_{l} c_l \cdot \pi(x, l)]$.
- Empirical residual harm is defined as $R(\pi) = \mathbb{E}_{(x, l, i, b)}[Y \cdot (1 - \pi(x, l))]$.
- Under a fixed acceptable residual harm constraint $\gamma$:
  $$\min_{\pi} V(\pi) \quad \text{subject to} \quad R(\pi) \le \gamma$$
- **Null Hypothesis ($H_{0, \text{policy}}$):** An execution-state-conditioned policy $\pi_{\text{state}}$ does not reduce verification cost $V(\pi)$ compared to the best static-plus-input policy $\pi_{\text{static+input}}$ at equal residual harm $R(\pi) \le \gamma$.
- **Alternative Hypothesis ($H_{1, \text{policy}}$):** $\pi_{\text{state}}$ achieves a strictly lower verification cost $V(\pi_{\text{state}}) < V(\pi_{\text{static+input}})$ while maintaining $R \le \gamma$.

---

## 4. Methodological Safeguards
1. **No Inference-Time Fault Injections:** Offline fault injection is used solely to generate ground-truth labels for training and evaluating consequence estimators. Inference-time scheduling relies strictly on clean features.
2. **Strict Data & Fault Isolation:** Train and test sets are partitioned by input sample identity and fault coordinates to prevent memorization or data leakage.
3. **Reproducibility Guarantee:** All findings must be supported by automated test suites and logged artifacts.
