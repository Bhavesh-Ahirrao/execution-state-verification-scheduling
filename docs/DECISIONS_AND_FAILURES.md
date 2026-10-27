# Decisions, Trade-Offs, & Failures Log

---

## 1. Architectural & Methodological Decisions

### Decision 001: Strict Exclusion of Missing Historical Data
- **Context:** Historical artifacts (Notebooks 0–5, Exp 2B CSV, PDFs) are absent from the local workspace.
- **Alternatives Considered:**
  1. Reconstruct estimated tables from past conversation summaries.
  2. Start fresh with a documented pipeline and treat past numbers as unverified historical observations.
- **Decision:** Selected Option 2. Fabricating or assuming numbers compromises scientific integrity. All empirical data must be generated directly by reproducible code in this repository.

### Decision 002: In-Memory PyTorch Bit-Flip Injection via Bitwise Reinterpretation
- **Context:** Need an efficient, deterministic bit-level fault injection engine for FP32 tensors.
- **Alternatives Considered:**
  1. Transfer tensors to CPU, convert to NumPy/ctypes, flip bits, transfer back to GPU.
  2. Pure PyTorch tensor manipulation using `.view(torch.int32)` and `torch.bitwise_xor`.
  3. External third-party injection libraries (e.g. PyTorchFI).
- **Decision:** Selected Option 2. PyTorch's native `tensor.view(torch.int32)` with `torch.bitwise_xor` allows bit manipulation in-place on the device (GPU or CPU) without host-device synchronization bottlenecks or external dependencies.

### Decision 003: Disjoint Splitting by Input and Fault Identity
- **Context:** Risk of data leakage in consequence estimation.
- **Alternatives Considered:**
  1. Random sampling of (input, layer, bit) tuples without stratification.
  2. Disjoint input splits only.
  3. Disjoint input splits and disjoint fault coordinates (evaluating on unseen inputs and distinct injection coordinates).
- **Decision:** Selected Option 3 to ensure consequence estimators generalize to novel inputs and diverse fault coordinates rather than memorizing localized sensitivities.

---

## 2. Technical Failures & Bugs Discovered

### Failure 001: NumPy 2.x ABI Breakage in Base Python Environment
- **Symptom:** Executing `python -c "import sklearn"` failed with:
  ```
  AttributeError: _ARRAY_API not found
  ImportError: numpy.core.multiarray failed to import
  UserWarning: A NumPy version >=1.21.6 and <1.28.0 is required for this version of SciPy (detected version 2.2.6)
  ```
- **Root Cause:** The global environment has `numpy==2.2.6`, while installed builds of `scipy==1.11.4` and `scikit-learn==1.7.1` were compiled against the NumPy 1.x C-API.
- **Mitigation:**
  - Pinned `numpy>=1.24.0,<2.0.0` in `requirements.txt`.
  - For Task 1, create a clean virtual environment or run `python -m pip install "numpy<2.0.0"` before estimator development.

---

## 3. Decisions Pending Advisor Approval
1. **Selection of Primary Consequence Estimator:** Logistic Regression versus LightGBM/Random Forest for baseline predictive value evaluation.
2. **Harm Metric Thresholds:** Definition of composite harm threshold $\tau_\infty = 2.0$ logit deviation versus pure top-1 misclassification.
3. **Layer Hook Points:** Verifying intermediate outputs after residual addition vs. after ReLU activations.
