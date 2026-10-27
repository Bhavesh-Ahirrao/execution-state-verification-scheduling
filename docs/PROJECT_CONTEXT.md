# Project Context Snapshot

**Durable Research Context & Knowledge Base**

---

## 1. Problem Statement & Terminology
- **Domain:** Fault tolerance and runtime verification in deep neural network inference memory.
- **Core Hypothesis:** Clean execution-state features provide incremental predictive power regarding conditional fault consequence beyond static architecture and input-level features, allowing lower verification costs under fixed empirical residual-harm constraints.
- **Key Terms:**
  - *Clean Inference:* Standard forward pass without injected faults.
  - *Controlled Corruption:* Ground-truth FP32 bit-flip in an intermediate activation tensor.
  - *Fault Consequence:* Divergence in logits or discrete prediction label between clean and corrupted runs.
  - *Static Features:* Architecture-level metrics (layer depth, parameter count, tensor dimensions).
  - *Input Features:* Clean prediction confidence, margin, input norm.
  - *Execution-State Features:* Intermediate activation statistics (L2 norm, variance, sparsity, max abs) extracted during the clean pass *before* verification.
  - *Verification Policy ($\pi$):* Scheduling mechanism allocating verification budget across layers.
  - *Residual Harm ($R$):* Proportion of unmitigated harmful faults allowed under policy $\pi$.
  - *Verification Cost ($V$):* Total verification budget consumed.

---

## 2. Experimental Design & Architecture
- **Model:** ResNet-18 (PyTorch).
- **Dataset:** CIFAR-10 ($32 \times 32$ images, 10 classes).
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA active).
- **Baselines for Comparison:**
  1. *Uniform Random Policy:* Randomly verifies layers up to budget.
  2. *Static Vulnerability Policy:* Prioritizes layers based on offline empirical sensitivity.
  3. *Input Vulnerability Policy:* Schedules verification based on input-level confidence/margin.
  4. *Static + Input Combined Policy:* Jointly optimizes over static and input features.
  5. *Proposed Policy:* Static + Input + Clean Execution-State conditioned scheduler.

---

## 3. Established vs. Unverified Status
- **Established in Workspace:**
  - Clean repository setup, baseline config schema, and governance framework.
  - GPU execution capability confirmed on Windows host.
- **Unverified Historical Claims:**
  - Any sensitivity percentages or layer vulnerability rankings from past conversations are treated as unverified historical observations until regenerated.

---

## 4. Current Limitations & Active Decisions
- **NumPy 2.x Incompatibility:** Scikit-learn and SciPy currently broken in the global Python environment due to NumPy 2.2.6; must be pinned to `<2.0.0`.
- **Offline vs. Online:** Ground-truth fault injection is strictly an offline training/evaluation mechanism. No faults are injected during inference-time scheduling.
