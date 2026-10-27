# Decisions, Trade-Offs, & Failures Log

---

## 1. Architectural & Methodological Decisions

### Decision 001: Strict Exclusion of Missing Historical Data
- **Context:** Historical artifacts (Notebooks 0–5, Exp 2B CSV, PDFs) are absent from the local workspace.
- **Decision:** Start fresh with a documented pipeline; treat past numbers as unverified historical observations until reproduced.

### Decision 002: In-Memory PyTorch Bit-Flip Injection via Bitwise Reinterpretation
- **Context:** Need an efficient, deterministic bit-level fault injection engine for FP32 tensors.
- **Decision:** Selected native PyTorch integer reinterpretation (`tensor.view(torch.int32)` with `torch.bitwise_xor`) to avoid host-device CPU/GPU synchronization overhead.

### Decision 003: Disjoint Splitting by Input and Fault Identity
- **Context:** Preventing data leakage in consequence estimation.
- **Decision:** Partition data by disjoint input instances and independent fault coordinate draws.

### Decision 004: ResNet-18 CIFAR-10 Adaptation Stem
- **Context:** Standard torchvision ResNet-18 is designed for ImageNet ($224 \times 224$ images, initial $7 \times 7$ conv with stride 2 and maxpooling), which reduces CIFAR-10's $32 \times 32$ spatial dimension too aggressively ($4 \times 4$ after stage 1).
- **Alternatives Considered:**
  1. Interpolate CIFAR-10 images to $224 \times 224$ before inference (huge memory/compute overhead).
  2. Adapt ResNet-18 stem with $3 \times 3$ stride-1 convolution and remove maxpooling (`nn.Identity()`).
- **Decision:** Selected Option 2. Standard practice in computer vision literature for CIFAR benchmarks. Provides realistic activation maps ($32 \times 32$, $16 \times 16$, $8 \times 8$, $4 \times 4$).

### Decision 005: Clean Summary Feature Extraction
- **Context:** Intermediate activation tensors across 4 residual blocks are multi-megabyte. Passing raw tensors to consequence estimators is computationally prohibitive.
- **Decision:** Extract five summary execution-state statistics per layer: L2 norm, variance, sparsity ratio (zero fraction post-ReLU), max absolute value, and saturation ratio (>3 std dev). Retaining raw tensors is strictly opt-in for ground-truth fault injection.

---

## 2. Technical Failures & Resolutions Log

### Failure 001: NumPy 2.x ABI Breakage in Base Python Environment
- **Symptom:** `ImportError: numpy.core.multiarray failed to import` when importing `sklearn` or `scipy.sparse`.
- **Root Cause:** Environment had `numpy==2.2.6` which broke compiled C-extensions in `scipy==1.11.4` and `scikit-learn==1.7.1`.
- **Resolution:** Executed `python -m pip install "numpy<2.0.0"`. `numpy-1.26.4` was successfully installed. Tested and confirmed clean imports across all dependencies.

### Failure 002: Missing Test Harness
- **Symptom:** `ModuleNotFoundError: No module named 'pytest'` when running tests.
- **Root Cause:** Base environment did not have `pytest` installed.
- **Resolution:** Executed `python -m pip install pytest` (installed `pytest-9.1.1`). Automated test suite ran with 100% pass rate.

---

## 3. Decisions Pending Advisor Review
1. **Consequence Estimator Architecture:** Regularized Logistic Regression vs Gradient-Boosted Trees for incremental predictive value testing.
2. **Composite Harm Metric Threshold:** Setting $\tau_\infty = 2.0$ logit deviation vs strictly top-1 discrete misclassification.
