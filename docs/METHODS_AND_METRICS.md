# Methods, Metrics, & Fault Model Specification

---

## 1. Mathematical Definitions of Outcome Metrics

Let $y \in \mathbb{R}^K$ denote the clean output logit vector for input $x \in \mathcal{X}$, where $K = 10$ for CIFAR-10. Let $\tilde{y} \in \mathbb{R}^K$ denote the corrupted output logit vector resulting from a controlled fault injection.

### 1.1 Maximum Absolute Logit Disturbance
The $L_\infty$ distance between clean and corrupted logits captures the peak displacement induced in any class score:
$$D_\infty(y, \tilde{y}) = \|y - \tilde{y}\|_\infty = \max_{k \in \{1, \dots, K\}} |y_k - \tilde{y}_k|$$

### 1.2 Relative Output Disturbance
To account for logit magnitude variations across inputs, the relative $L_2$ disturbance is computed with a strictly defined numerical stabilizer $\epsilon = 10^{-7}$:
$$D_{\text{rel}}(y, \tilde{y}) = \frac{\|y - \tilde{y}\|_2}{\|y\|_2 + \epsilon}$$

### 1.3 Prediction-Label Change (Top-1 Class Flip)
The discrete misclassification indicator:
$$\Delta_{\text{pred}}(y, \tilde{y}) = \mathbb{I}\left( \operatorname{argmax}_{k} y_k \neq \operatorname{argmax}_{k} \tilde{y}_k \right)$$

### 1.4 Non-Finite Activation / Logit Indicator
Numerical overflows or division-by-zero produce non-finite values ($\text{NaN}$ or $\pm \infty$):
$$\Delta_{\text{non-finite}}(\tilde{y}) = \mathbb{I}\left( \exists k : \operatorname{isnan}(\tilde{y}_k) \lor \operatorname{isinf}(\tilde{y}_k) \right)$$

### 1.5 Composite Harmful-Fault Event
A composite binary ground-truth label $Y \in \{0, 1\}$ is defined:
$$Y = \mathbb{I}\left( \Delta_{\text{pred}}(y, \tilde{y}) = 1 \lor \Delta_{\text{non-finite}}(\tilde{y}) = 1 \lor D_\infty(y, \tilde{y}) \ge \tau_\infty \right)$$
where $\tau_\infty$ is an empirically defined threshold (default: $2.0$).

---

## 2. Fault Model Specification

### 2.1 Target Representation: IEEE 754 Single-Precision Floating-Point (FP32)
A 32-bit floating-point number $v$ comprises:
- 1 Sign bit ($b_{31}$)
- 8 Exponent bits ($b_{30} \dots b_{23}$) with bias $127$
- 23 Mantissa (fraction) bits ($b_{22} \dots b_{0}$)

$$v = (-1)^{b_{31}} \cdot 2^{(\sum_{j=0}^{7} b_{23+j} 2^j) - 127} \cdot \left( 1 + \sum_{j=0}^{22} b_j 2^{-(23-j)} \right)$$

### 2.2 Bit-Flip Injection Mechanism
A fault flips a single target bit $b \in \{0, \dots, 31\}$ in a target element $v \in \mathbb{R}$:
1. Bitwise reinterpret $v$ as an unsigned 32-bit integer: $u = \text{reinterpret\_cast<uint32>}(v)$.
2. Apply bitwise XOR with mask $2^b$: $u' = u \oplus (1 \ll b)$.
3. Reinterpret back to float: $v' = \text{reinterpret\_cast<float32>}(u')$.

*Note on Implementation:* In PyTorch, this is implemented deterministically using `tensor.view(torch.int32)` with `torch.bitwise_xor` without copying the tensor off-device.

### 2.3 Injection Targets & Persistence
- **Target Regions:** Intermediate post-activation tensors of ResNet-18 residual blocks (`layer1`, `layer2`, `layer3`, `layer4`).
- **Persistence:** **Transient single-event upset (SEU)**. The fault is injected during a single forward pass; weights remain uncorrupted.
- **Sampling Strategy:** Stratified random sampling across layers, spatial coordinates, and bit positions (stratified by sign, exponent, and mantissa bins).

---

## 3. Feature Spaces

To rigorously test incremental value, features are partitioned into three clean information tiers:

### 3.1 Static Layer Features ($\Phi_{\text{static}}$)
Available entirely offline without seeing input $x$:
1. `layer_depth_index`: Normalized layer depth in $[0, 1]$.
2. `layer_parameter_count`: Number of trainable parameters in the block.
3. `tensor_element_count`: Total elements $C \times H \times W$ of the target tensor.
4. `weight_frobenius_norm`: $\|W_l\|_F$ of the block's convolutional kernels.

### 3.2 Input-Level Features ($\Phi_{\text{input}}$)
Computed on input $x$ or pre-verification clean outputs:
1. `clean_top1_confidence`: $\max_k \operatorname{softmax}(y)_k$.
2. `clean_top1_top2_margin`: Difference between highest and second-highest softmax probabilities.
3. `clean_predictive_entropy`: $-\sum_{k} p_k \log p_k$.
4. `input_frobenius_norm`: $\|x\|_2$.

### 3.3 Clean Execution-State Features ($\Phi_{\text{state}}$)
Computed on clean intermediate activation $A^{(l)}$ *before* any hypothetical fault occurs:
1. `clean_activation_l2_norm`: $\frac{1}{N} \|A^{(l)}\|_2$.
2. `clean_activation_variance`: $\operatorname{Var}(A^{(l)})$.
3. `clean_activation_sparsity_ratio`: Fraction of zero-valued elements $\frac{1}{N} \sum \mathbb{I}(A^{(l)}_{i} == 0)$ (post-ReLU).
4. `clean_activation_max_abs`: $\max |A^{(l)}_i|$.
5. `clean_activation_saturation_ratio`: Fraction of activations exceeding a standard activation percentile.

---

## 4. Consequence Estimator & Evaluation Protocols

A consequence estimator $\hat{g}(\Phi)$ predicts the probability of a harmful event $P(Y = 1 \mid \Phi)$.

### 4.1 Incremental Predictive Value Evaluation
Estimators are trained under three feature sets:
1. Model A: $\Phi_{\text{static}}$
2. Model B: $\Phi_{\text{static}} \cup \Phi_{\text{input}}$
3. Model C: $\Phi_{\text{static}} \cup \Phi_{\text{input}} \cup \Phi_{\text{state}}$

Metrics evaluated on a held-out test split:
- **AUROC** (Area under ROC Curve)
- **AUPRC** (Area under Precision-Recall Curve, critical for class imbalance where harmful faults are rare)
- **Brier Score** (Mean squared calibration error)
- **DeLong Test / Bootstrap CI** on $\Delta \text{AUROC}$ to establish statistical significance.

### 4.2 Policy Utility & Cost vs. Residual Harm Evaluation
A verification policy $\pi(x, l) \in \{0, 1\}$ selects whether layer $l$ is verified for input $x$.
- Verification Cost $V(\pi) = \frac{1}{|\mathcal{D}_{\text{test}}|} \sum_{x} \sum_{l} \pi(x, l) \cdot \text{Cost}(l)$.
- Residual Harm $R(\pi) = \frac{\sum_{i=1}^{M} Y_i \cdot (1 - \pi(x_i, l_i))}{\sum_{i=1}^{M} Y_i}$.
- **Decision Rule:** For a target constraint $R(\pi) \le \gamma$, rank candidates by estimated risk $\hat{g}(\Phi)$ and schedule verification until the residual harm threshold is satisfied.
- **Comparison:** Compare verification cost $V(\pi)$ required by $\pi_{\text{state}}$ versus $\pi_{\text{static+input}}$, $\pi_{\text{static}}$, and $\pi_{\text{uniform}}$.

---

## 5. Strict Data Partitioning & Leakage Prevention
To prevent data contamination:
1. **Input Split:** The CIFAR-10 test set is partitioned into disjoint splits: Training ($70\%$), Validation ($15\%$), Evaluation ($15\%$).
2. **Fault Coordinate Disjointness:** Evaluation runs use independently drawn random bit locations and spatial coordinates, ensuring the consequence model does not memorize exact bit coordinates.
