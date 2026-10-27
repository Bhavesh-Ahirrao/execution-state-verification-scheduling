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
  - *Static Features:* Architecture-level metrics (layer depth, parameter count, tensor dimensions, weight norm).
  - *Input Features:* Clean prediction confidence, margin, entropy, input norm.
  - *Execution-State Features:* Intermediate activation statistics (L2 norm, variance, sparsity, max abs, saturation ratio) extracted during the clean pass *before* verification.
  - *Verification Policy ($\pi$):* Scheduling mechanism allocating verification budget across layers.
  - *Residual Harm ($R$):* Proportion of unmitigated harmful faults allowed under policy $\pi$.
  - *Verification Cost ($V$):* Total verification budget consumed.

---

## 2. Experimental Design & Architecture
- **Model:** ResNet-18 adapted for CIFAR-10 ($3 \times 3$ stride 1 conv stem, identity maxpool, 10-class linear head).
- **Forward & Downstream Hooks:** PyTorch forward hooks on `layer1`, `layer2`, `layer3`, `layer4` with mathematically exact `forward_downstream()` support.
- **Fault Injector:** In-place FP32 bit-flip engine using `torch.bitwise_xor` on `int32` tensor views without host-device data copies.
- **Outcome Metrics:** $D_\infty$, $D_{\text{rel}}$ (with $\epsilon = 10^{-7}$), top-1 label flip, non-finite checks, and composite harm $Y$.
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
  - 19 automated unit tests passing 100% via `pytest` across model, fault injection, and outcome metrics modules.
  - Hardware-accurate in-place IEEE 754 bit mutation on GPU and CPU.
  - Downstream propagation equivalence ($\Delta = 0.0$).
  - Full suite of outcome metrics and non-finite guards.
- **Unverified Historical Claims:**
  - Any sensitivity percentages or layer vulnerability rankings from past conversations are treated as unverified historical observations until regenerated.

---

## 4. Current Limitations & Active Decisions
- **Sign Bit Masking:** Uses `-2147483648` in two's complement for bit 31 to avoid Python/PyTorch integer overflow.
- **Downstream Acceleration:** `forward_downstream()` used during ground-truth generation to eliminate redundant upstream layer computation.
