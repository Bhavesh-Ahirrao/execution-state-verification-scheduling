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
- **Context:** If multiple faults are evaluated per input image, standard random row splitting would place the same input image in both training and test sets, allowing estimators to memorize sample-specific features (input norm, entropy, margins).
- **Decision:** Partition rows strictly by unique `sample_id` values. All fault injections belonging to a given input sample are assigned exclusively to either train, validation, or test.

### Decision 009: Nested Feature Tier Hierarchy
- **Context:** Evaluating incremental predictive value requires cleanly isolating what each tier contributes.
- **Decision:** Defined nested tiers:
  1. `static`: $\Phi_{\text{static}} \cup \Phi_{\text{fault}}$
  2. `static_plus_input`: $\Phi_{\text{static}} \cup \Phi_{\text{fault}} \cup \Phi_{\text{input}}$
  3. `static_plus_input_plus_state`: $\Phi_{\text{static}} \cup \Phi_{\text{fault}} \cup \Phi_{\text{input}} \cup \Phi_{\text{state}}$
  This allows testing Hypothesis 1 via $\Delta\text{AUROC} = \text{AUROC}_{\text{Tier 3}} - \text{AUROC}_{\text{Tier 2}}$.

### Decision 010: Stratified Bootstrap Resampling for Hypothesis Testing
- **Context:** Assessing whether $\Delta\text{AUROC} > 0$ is statistically significant without relying on asymptotic normal approximations (which fail under imbalanced datasets).
- **Decision:** Implemented non-parametric paired bootstrap resampling across 1,000 resamples to generate empirical 95% confidence intervals and exact one-sided empirical p-values: $p = \frac{1}{B} \sum \mathbb{I}(\Delta \le 0)$.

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
1. **Calibration Assessment:** Whether to include Platt scaling / Isotonic regression if uncalibrated Brier scores exceed $0.15$.
2. **Threshold Sensitivity:** Whether composite harm should dynamically calibrate $\tau_\infty$ based on empirical baseline distribution percentiles.
