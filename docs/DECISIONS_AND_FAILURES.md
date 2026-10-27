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
- **Decision:** Adapted ResNet-18 stem with $3 \times 3$ stride-1 convolution and removed maxpooling (`nn.Identity()`). Preserves spatial maps ($32 \times 32 \to 16 \times 16 \to 8 \times 8 \to 4 \times 4$).

### Decision 005: Clean Summary Feature Extraction
- **Context:** Intermediate activation tensors across 4 residual blocks are multi-megabyte. Passing raw tensors to consequence estimators is computationally prohibitive.
- **Decision:** Extract five summary execution-state statistics per layer: L2 norm, variance, sparsity ratio (zero fraction post-ReLU), max absolute value, and saturation ratio (>3 std dev).

### Decision 006: In-Place Two's Complement Mask Representation for Bit Flips
- **Context:** PyTorch `int32` tensors represent bits 0..31 in two's complement. The sign bit $b_{31}$ cannot be represented as Python's positive `2147483648` without triggering a PyTorch integer overflow exception.
- **Decision:** Use `-2147483648` for bit 31 and `(1 << bit_pos)` for bits $0 \dots 30$. This provides bit-accurate bitwise XOR in signed 32-bit integer space.

### Decision 007: Exact Downstream Forward Propagation (`forward_downstream`)
- **Context:** During offline ground-truth fault injection, evaluating the corrupted output requires passing the corrupted intermediate tensor to subsequent layers. Re-running from the input image $x$ re-executes all upstream layers needlessly.
- **Decision:** Implemented `forward_downstream(layer_name, corrupted_act)` in `HookedResNet18`. Because upstream layers are unaffected by a transient fault at layer $l$, this downstream propagation produces bitwise identical logits ($\Delta = 0.0$) while saving up to $70\%$ of forward-pass FLOPs.

---

## 2. Technical Failures & Resolutions Log

### Failure 001: NumPy 2.x ABI Breakage in Base Python Environment
- **Symptom:** `ImportError: numpy.core.multiarray failed to import` when importing `sklearn` or `scipy.sparse`.
- **Resolution:** Downgraded to `numpy-1.26.4`.

### Failure 002: Missing Test Harness
- **Symptom:** `ModuleNotFoundError: No module named 'pytest'` when running tests.
- **Resolution:** Installed `pytest-9.1.1`.

### Failure 003: PyTorch Signed `int32` Conversion Overflow
- **Symptom:** `RuntimeError: value cannot be converted to type int32 without overflow` when executing `torch.tensor([1 << 31], dtype=torch.int32)`.
- **Root Cause:** In Python 3, `1 << 31` evaluates to $+2,147,483,648$, which exceeds `INT32_MAX` ($+2,147,483,647$).
- **Resolution:** Passed `-2147483648` for bit position 31, which corresponds to the exact bitmask `0x80000000` in 32-bit two's complement.

---

## 3. Decisions Pending Advisor Review
1. **Consequence Estimator Architecture:** Regularized Logistic Regression vs Gradient-Boosted Trees (LightGBM/XGBoost) for baseline predictive value evaluation.
2. **Threshold Sensitivity:** Whether composite harm should dynamically calibrate $\tau_\infty$ based on empirical baseline distribution percentiles (e.g. 95th percentile of clean variation).
