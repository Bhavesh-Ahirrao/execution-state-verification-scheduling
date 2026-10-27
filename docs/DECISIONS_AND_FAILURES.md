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
- **Symptom:** Printing Unicode table border glyphs (`┌`, `─`, `┬`, `┐`) raised `UnicodeEncodeError: 'charmap' codec can't encode characters` in Windows PowerShell under the default `cp1252` encoding.
- **Resolution:** Replaced Unicode box characters with cross-platform standard ASCII characters (`+`, `-`, `|`), ensuring flawless terminal rendering across all Windows codepages.

---

## 3. Decisions Pending Advisor Review
1. **Scientific Interpretation of Hypothesis 1:** In our empirical run, clean execution-state features improved AUPRC ($0.619 \to 0.6405$) and reduced verification cost by $25.0\%$, but $\Delta\text{AUROC}$ was $-0.0038$ (95% CI spanning zero). How should this trade-off between threshold-free AUROC and precision-recall/policy utility be contextualized in the project report?
