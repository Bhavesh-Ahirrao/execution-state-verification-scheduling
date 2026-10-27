# Project Context Snapshot

**Durable Research Context & Knowledge Base**

---

## 1. Problem Statement & Terminology
- **Domain:** Fault tolerance and runtime verification in deep neural network inference memory.
- **Core Hypothesis:** Clean execution-state features provide incremental predictive power regarding conditional fault consequence beyond static architecture and input-level features, allowing lower verification costs under fixed empirical residual-harm constraints.
- **Key Terms:**
  - *Clean Inference:* Standard forward pass without injected faults.
  - *Controlled Corruption:* Ground-truth FP32 bit-flip in an intermediate activation tensor.
  - *Fault Consequence:* Divergence in logits ($D_\infty$, $D_{\text{rel}}$) or discrete prediction label between clean and corrupted runs.
  - *Static Features ($\Phi_{\text{static}}$):* Layer depth index, parameter count, tensor dimensions, weight norm.
  - *Input Features ($\Phi_{\text{input}}$):* Clean prediction confidence, margin, entropy, input norm.
  - *Execution-State Features ($\Phi_{\text{state}}$):* Intermediate activation statistics (L2 norm, variance, sparsity, max abs, saturation ratio) extracted during clean forward pass.
  - *Nested Models:* Model A ($\Phi_{\text{static}}$), Model B ($\Phi_{\text{static}} \cup \Phi_{\text{input}}$), Model C ($\Phi_{\text{static}} \cup \Phi_{\text{input}} \cup \Phi_{\text{state}}$).
  - *Incremental Predictive Value (Hypothesis 1):* $\Delta\text{AUROC} = \text{AUROC}_C - \text{AUROC}_B > 0$.
  - *Verification Policy ($\pi$):* Scheduling mechanism allocating verification budget across layers.
  - *Residual Harm ($R$):* Proportion of unmitigated harmful faults allowed under policy $\pi$.
  - *Verification Cost ($V$):* Total verification budget consumed.
  - *Policy Utility (Hypothesis 2):* $V(\pi_C) < V(\pi_B)$ subject to $R(\pi) \le \gamma$.

---

## 2. Experimental Design & Architecture
- **Model:** ResNet-18 adapted for CIFAR-10 ($3 \times 3$ stride 1 conv stem, identity maxpool, 10-class linear head).
- **Forward & Downstream Hooks:** PyTorch forward hooks on `layer1`, `layer2`, `layer3`, `layer4` with mathematically exact `forward_downstream()` support.
- **Fault Injector:** In-place FP32 bit-flip engine using `torch.bitwise_xor` on `int32` tensor views without host-device data copies.
- **Outcome Metrics:** $D_\infty$, $D_{\text{rel}}$ (with $\epsilon = 10^{-7}$), top-1 label flip, non-finite checks, and composite harm $Y$.
- **Feature Extraction & Split:** Tabular assembler with strict sample identity partitioning ensuring 0% sample leakage.
- **Consequence Estimators:** Class-balanced Logistic Regression and HistGradientBoostingClassifier with paired bootstrap hypothesis testing.
- **Verification Policies:** 5 distinct policies (Uniform Random, Static Layer, Input Margin, Static+Input, State-Conditioned) with validation threshold calibration.
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA active).

---

## 3. Established vs. Unverified Status
- **Established & Verified in Workspace:**
  - 31 automated unit tests passing 100% via `pytest` across all 5 test suites.
  - Hardware-accurate in-place IEEE 754 bit mutation on GPU and CPU.
  - Zero sample identity overlap across dataset splits.
  - Estimator pipelines and bootstrap confidence interval machinery verified.
  - Verification policy scheduling and Pareto evaluation frontier verified.
- **Unverified Historical Claims:**
  - Any sensitivity percentages or layer vulnerability rankings from past conversations are treated as unverified historical observations until regenerated.

---

## 4. Current Limitations & Active Decisions
- **Calibration Split:** Thresholds are calibrated strictly on validation data to eliminate optimistic bias on the test set.
- **Pareto Sweeps:** Evaluated across multiple empirical residual-harm targets $\gamma \in [0.01, 0.20]$.
