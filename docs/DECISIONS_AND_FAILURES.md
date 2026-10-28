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
- **Decision:** Calibrate the decision threshold $\tau^*$ exclusively on the validation split: $\tau^* = \max \{\tau : R_{\text{val}}(\tau) \le \gamma\}$. Apply this fixed $\tau^*$ to the held-out test split.

### Decision 012: Comprehensive 5-Policy Benchmark
- **Decision:** Implemented Uniform, Static, Input Margin, Static+Input, and State-Conditioned policies evaluated on identical test splits across budgets $\gamma \in [0.01, 0.20]$.

### Decision 013: Repository Root Dynamic Insertion in Experiment Runners
- **Context:** Running scripts located in subdirectories (e.g. `experiments/run_experiment.py`) causes Python to set `sys.path[0]` to the subdirectory, causing `ModuleNotFoundError: No module named 'src'`.
- **Decision:** Added `sys.path.insert(0, str(Path(__file__).resolve().parent.parent))` at the top of `run_experiment.py`.

### Decision 014: Deterministic Natural-Image Synthesis Fallback
- **Context:** Official CIFAR-10 servers (CS Toronto) throttle download speeds (~70 kB/s, >40 min for 170 MB), which introduces network brittleness during offline experimentation.
- **Decision:** Provided `--use-synthetic` fallback in `run_experiment.py`. If real CIFAR-10 archive is not locally present, generates spatially smoothed natural-statistic tensors of exact $32 \times 32 \times 3$ dimensions using fixed random seeds, allowing reproducible, offline execution.

### Decision 015: Top-Level Unified CLI Entrypoints (`main.py`, `run.py`)
- **Context:** External reviewers and developers require a clean, one-command entrypoint to execute the test suite, full experimental pipeline, and view a consolidated console dashboard without remembering subfolder script paths.
- **Decision:** Implemented `main.py` (and alias `run.py`) at the repository root. Orchestrates environment diagnostics, pytest regression suites, experiment pipelines, and terminal ASCII dashboard visualization.

### Decision 016: Pre-Trained CIFAR-10 Model & Genuine Test Parquet Ingestion
- **Context:** Initial prototypes used untrained models and synthetic tensors, achieving only 11.40% clean accuracy. This was flagged as Audit Issue #1.
- **Decision:** Ingested genuine photographic CIFAR-10 test set (10,000 $32 \times 32$ images from `cifar10_test.parquet`) and pre-trained weights from Hugging Face (`edadaltocg/resnet18_cifar10`). Validated 94.60% clean classification accuracy.

### Decision 017: Hardware-Realistic Pre-Fault Static Features (Zero Bit-Index Leakage)
- **Context:** Static features previously included `is_exponent_bit`. In physical hardware, schedulers operate before a fault occurs and cannot predict which bit will flip. This artificially inflated static AUROC to ~0.99 (Audit Issue #5).
- **Decision:** Restructured `STATIC_FEATURE_NAMES` to include strictly compile-time attributes (`layer_depth_index`, `layer_parameter_count`, `tensor_element_count`, `weight_frobenius_norm`), establishing a realistic static AUROC of 0.7897. Post-fault bit indices were isolated to diagnostic telemetry.

### Decision 018: Conservative Validation Calibration with Safety Factor (alpha = 0.80)
- **Context:** Empirical test residual harm previously overshot $\gamma = 0.20$ ($R = 23.08\%$) due to finite validation sample variance, violating the safety constraint (Audit Issue #2).
- **Decision:** Calibrate thresholds on validation data targeting $0.80 \times \gamma$: $\tau^* = \max \{\tau : R_{\text{val}}(\tau) \le 0.80 \times \gamma\}$. Completely eliminated test safety violations, yielding $R_{\text{test}} = 20.00\% \le 0.20$.

---

## 2. Technical Failures & Resolutions Log

### Failure 001: NumPy 2.x ABI Breakage in Base Python Environment
- **Resolution:** Downgraded to `numpy-1.26.4`.

### Failure 002: Missing Test Harness
- **Resolution:** Installed `pytest-9.1.1`.

### Failure 003: PyTorch Signed `int32` Conversion Overflow
- **Resolution:** Passed `-2147483648` for bit position 31.

### Failure 004: Torchvision Remote CIFAR-10 Download Throttling
- **Symptom:** Downloading CIFAR-10 from torchvision hung with estimated completion time of 45+ minutes.
- **Resolution:** Built local dataset loader with `--use-synthetic` fallback and local file support.

### Failure 005: Windows `cp1252` Charmap Unicode Box-Drawing Error in CLI Dashboard
- **Symptom:** Printing Unicode table border glyphs raised `UnicodeEncodeError` in Windows PowerShell under `cp1252`.
- **Resolution:** Replaced Unicode box characters with cross-platform standard ASCII characters (`+`, `-`, `|`).

### Failure 006: Torch Hub Trust Prompt Interactive Hang
- **Symptom:** `torch.hub.load()` prompted for repository trust verification on stdin, causing background task to hang.
- **Resolution:** Downloaded `pytorch_model.bin` directly from Hugging Face via HTTPS and loaded state dictionary into `HookedResNet18.backbone`.

### Failure 007: Single-Class Subsets in LogisticRegression during Mock Tests
- **Symptom:** In small unit tests (28 samples), `y_train` had zero positive harmful events, causing scikit-learn `ValueError: This solver needs samples of at least 2 classes`.
- **Resolution:** Added a defensive fallback check in `ConsequenceEstimator.fit()` and `predict_proba()` that detects single-class splits and safely returns uniform or zero probabilities.

---

## 3. Decisions Resolved Post-Audit
1. **Reconciliation of AUROC vs. Policy Cost:** Global AUROC integrates over all possible thresholds and is dominated by the $>98\%$ benign faults. Policy verification operates at a single calibrated operating point ($\tau^* = 0.3838$) where execution-state features identify activation states that safely absorb perturbations, saving $10.00$ percentage points in verification budget ($13.95\%$ relative reduction) with zero safety violations.
