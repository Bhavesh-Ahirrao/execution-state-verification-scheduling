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
  - *Static Features:* Architecture-level metrics (layer depth, parameter count, tensor dimensions, weight norm).
  - *Input Features:* Clean prediction confidence, margin, entropy, input norm.
  - *Execution-State Features:* Intermediate activation statistics (L2 norm, variance, sparsity, max abs, saturation ratio) extracted during the clean pass *before* verification.
  - *Verification Policy ($\pi$):* Scheduling mechanism allocating verification budget across layers.
  - *Residual Harm ($R$):* Proportion of unmitigated harmful faults allowed under policy $\pi$.
  - *Verification Cost ($V$):* Total verification budget consumed.

---

## 2. Experimental Design & Architecture
- **Model:** ResNet-18 adapted for CIFAR-10 ($3 \times 3$ stride 1 conv stem, identity maxpool, 10-class linear head).
- **Hooks Implemented:** PyTorch forward hooks on `layer1`, `layer2`, `layer3`, `layer4`.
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
- **Established & Verified in Workspace:**
  - Python runtime stabilized with `numpy==1.26.4`, `scipy==1.11.4`, `scikit-learn==1.7.1`, and `pytest==9.1.1`.
  - `HookedResNet18` implemented in `src/model.py` and validated with 8 unit tests in `tests/test_model.py` (all passed).
  - Tensor shapes, finiteness, probability bounds, and memory clearing verified on RTX 3050 GPU.
- **Unverified Historical Claims:**
  - Any sensitivity percentages or layer vulnerability rankings from past conversations are treated as unverified historical observations until regenerated.

---

## 4. Current Limitations & Active Decisions
- **Stem Choice:** ResNet-18 stem adapted to $3 \times 3$ conv with stride 1 to avoid over-downsampling $32 \times 32$ CIFAR-10 inputs.
- **Offline vs. Online:** Ground-truth fault injection is strictly an offline training/evaluation mechanism. No faults are injected during inference-time scheduling.
