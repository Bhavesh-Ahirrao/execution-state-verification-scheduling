# Decisions, Trade-Offs, & Failures Log

---

## 1. Architectural & Methodological Decisions

### Decision 001: Strict Exclusion of Missing Historical Data
- **Decision:** Start fresh with a documented pipeline; treat past numbers as unverified historical observations until reproduced.

### Decision 002: In-Memory PyTorch Bit-Flip Injection via Bitwise Reinterpretation
- **Decision:** Selected native PyTorch integer reinterpretation (`tensor.view(torch.int32)` with `torch.bitwise_xor`) to avoid host-device CPU/GPU synchronization overhead.

### Decision 003: Disjoint Splitting by Input and Fault Identity
- **Decision:** Partition data by disjoint input instances and independent fault coordinate draws.

### Decision 004: ResNet-18 CIFAR-10 Adaptation Stem
- **Decision:** Adapted ResNet-18 stem with $3 \times 3$ stride-1 convolution and removed maxpooling (`nn.Identity()`). Preserves spatial maps ($32 \times 32 \to 16 \times 16 \to 8 \times 8 \to 4 \times 4$).

### Decision 005: Clean Summary Feature Extraction
- **Decision:** Extract five summary execution-state statistics per layer: L2 norm, variance, sparsity ratio (zero fraction post-ReLU), max absolute value, and saturation ratio (>3 std dev).

### Decision 006: In-Place Two's Complement Mask Representation for Bit Flips
- **Decision:** Use `-2147483648` for bit 31 and `(1 << bit_pos)` for bits $0 \dots 30$. Provides bit-accurate bitwise XOR in signed 32-bit integer space.

### Decision 007: Exact Downstream Forward Propagation (`forward_downstream`)
- **Decision:** Implemented `forward_downstream(layer_name, corrupted_act)` in `HookedResNet18`. Saves up to 70% forward FLOPs during ground-truth generation without altering mathematical logits.

### Decision 008: Disjoint Input Identity Partitioning (`split_dataset_disjoint`)
- **Decision:** Partition rows strictly by unique `sample_id` values. All fault injections belonging to a given input sample are assigned exclusively to either train, validation, or test.

### Decision 009: Nested Feature Tier Hierarchy
- **Decision:** Defined nested tiers: `static`, `static_plus_input`, and `static_plus_input_plus_state`.

### Decision 010: Stratified Bootstrap Resampling for Hypothesis Testing
- **Decision:** Implemented non-parametric paired bootstrap resampling across 1,000 resamples to generate empirical 95% confidence intervals and exact one-sided empirical p-values: $p = \frac{1}{B} \sum \mathbb{I}(\Delta \le 0)$.

### Decision 011: Strict Validation Set Threshold Calibration
- **Context:** Deciding when to verify a layer based on risk $\hat{p} \ge \tau$ requires choosing threshold $\tau$. If $\tau$ were chosen on the test set to satisfy $R \le \gamma$, the resulting verification cost $V$ would be optimistically biased.
- **Decision:** Calibrate the decision threshold $\tau^*$ exclusively on the validation split: $\tau^* = \max \{\tau : R_{\text{val}}(\tau) \le \gamma\}$. Apply this fixed $\tau^*$ to the held-out test split to report unbiased test residual harm $R_{\text{test}}$ and test verification cost $V_{\text{test}}$.

### Decision 012: Comprehensive 5-Policy Benchmark
- **Context:** To evaluate Hypothesis 2 ($H_{1,\text{policy}}$), the execution-state policy must be compared against all standard baseline mechanisms.
- **Decision:** Implemented:
  1. `UniformRandomPolicy`
  2. `StaticLayerPolicy`
  3. `InputMarginPolicy`
  4. `StaticPlusInputPolicy`
  5. `StateConditionedPolicy` (Proposed)
  All 5 policies are calibrated on the exact same validation split and evaluated on the exact same test split across identical target harm constraints $\gamma \in [0.01, 0.20]$.

---

## 2. Technical Failures & Resolutions Log

### Failure 001: NumPy 2.x ABI Breakage in Base Python Environment
- **Resolution:** Downgraded to `numpy-1.26.4`.

### Failure 002: Missing Test Harness
- **Resolution:** Installed `pytest-9.1.1`.

### Failure 003: PyTorch Signed `int32` Conversion Overflow
- **Resolution:** Passed `-2147483648` for bit position 31.

---

## 3. Decisions Pending Advisor Review
1. **Cost Metric Weighting:** Whether verification cost should be weighted by relative layer FLOPs (e.g. `layer4` is computationally heavier than `layer1`) or treated as a uniform unit cost per layer verification.
