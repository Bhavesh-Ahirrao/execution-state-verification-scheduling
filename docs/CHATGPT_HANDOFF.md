# ChatGPT Research Advisor Handoff

**Session/Task:** Task 1 — Environment Stabilization & Foundation Model Forward Hooks  
**Date:** 2026-10-27  
**Advisor Audience:** External LLM Research Advisor (ChatGPT)

---

## 1. Project Identity
- **Working Title:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory* (Provisional)
- **Primary Research Question:**
  > Can clean execution-state information improve prediction of conditional fault consequence beyond static and input-level vulnerability information, and can this additional information reduce verification cost under a fixed empirical residual-harm constraint?
- **Objectives:**
  - Build an end-to-end reproducible PyTorch experimental framework.
  - Differentiate static, input-level, and clean execution-state features.
  - Profile controlled FP32 bit flips in ResNet-18 intermediate activations on CIFAR-10.
  - Train consequence estimators and evaluate incremental predictive power (AUROC, AUPRC).
  - Quantify verification cost savings under empirical residual-harm constraints $\gamma$.

---

## 2. Current Status
- **What Works:** 
  - Complete workspace governance and configuration schema.
  - Stabilized local Python runtime with zero ABI conflicts (`numpy==1.26.4`, `scipy==1.11.4`, `scikit-learn==1.7.1`, `torch==2.11.0+cu128`, `pytest==9.1.1`).
  - `HookedResNet18` class in `src/model.py` with clean forward pass, CIFAR-10 stem adaptation, forward hooks on `layer1`–`layer4`, static feature calculation, input feature calculation, and clean execution-state feature extraction.
  - 8 automated unit tests in `tests/test_model.py` passing 100% on NVIDIA GeForce RTX 3050 Laptop GPU.
- **What Does Not:** Nothing broken. Previous NumPy 2.x ABI failure has been resolved.
- **What Remains Incomplete:** Fault injection engine (`src/fault_injection.py`), outcome metrics suite (`src/outcome_metrics.py`), and downstream consequence/policy modeling.

---

## 3. Task Completed
- Remediated dependency conflict by downgrading NumPy to `1.26.4` and installing `pytest==9.1.1`.
- Built `src/model.py` containing `HookedResNet18`.
- Built `tests/test_model.py` testing shapes, numerical invariance, feature bounds, and cache cleanup.
- Ran test suite via pytest and confirmed 8/8 tests passed in 14.52s.

---

## 4. Implementation Details
- **Key Files Created:**
  - `src/model.py`: Implements `HookedResNet18(nn.Module)`.
    - Adaptations: $3 \times 3$ stride-1 `conv1`, `maxpool = nn.Identity()`, `fc = nn.Linear(512, 10)`.
    - PyTorch Forward Hooks: Attached to `layer1`, `layer2`, `layer3`, `layer4`.
    - Feature Extractors:
      - `extract_state_features(act)`: Returns per-sample normalized L2 norm, variance, sparsity ratio (zero fraction post-ReLU), max absolute value, and saturation ratio (>3 std dev).
      - `get_static_features()`: Returns layer depth index, parameter count, tensor dimensions, and weight Frobenius norm.
      - `get_input_features(x, logits)`: Returns clean top-1 confidence, top-1/top-2 margin, predictive Shannon entropy, and input norm.
      - Memory Management: `clear_activations()` method cleans detached activation tensors.
  - `tests/test_model.py`:
    - 8 unit tests covering instantiation, logit shapes, intermediate activation dimensions ($64\times 32\times 32$, $128\times 16\times 16$, $256\times 8\times 8$, $512\times 4\times 4$), forward logit bitwise invariance (tolerance 1e-6), execution-state feature bounds, static feature monotonicity, input feature probabilities, and activation cache clearing.

---

## 5. Scientific Rationale
- **CIFAR Stem Adaptation:** ResNet-18 designed for ImageNet ($224 \times 224$) with $7 \times 7$ conv and maxpool reduces CIFAR-10's $32 \times 32$ spatial grid to $4 \times 4$ at `layer1`. Modifying the stem preserves meaningful spatial activation maps ($32 \times 32 \to 16 \times 16 \to 8 \times 8 \to 4 \times 4$).
- **Numerical Invariance Guarantee:** A core requirement of runtime verification research is that instrumentation must not alter clean inference dynamics. `test_logit_invariance_with_hooks` verifies this invariance up to floating-point tolerance ($10^{-6}$).

---

## 6. Experimental Evidence
- **Commands Executed:**
  ```powershell
  python -m pip install "numpy<2.0.0"
  python -m pip install pytest
  python -c "import torch, torchvision, scipy, sklearn, yaml, pytest; print('All ML dependencies successfully verified!')"
  python -m pytest tests/test_model.py -v
  ```
- **Test Output Summary:**
  ```
  tests/test_model.py::test_model_instantiation PASSED                     [ 12%]
  tests/test_model.py::test_clean_forward_shape PASSED                     [ 25%]
  tests/test_model.py::test_intermediate_activation_shapes PASSED          [ 37%]
  tests/test_model.py::test_logit_invariance_with_hooks PASSED             [ 50%]
  tests/test_model.py::test_execution_state_features PASSED                [ 62%]
  tests/test_model.py::test_static_features PASSED                         [ 75%]
  tests/test_model.py::test_input_features PASSED                          [ 87%]
  tests/test_model.py::test_memory_cleanup PASSED                          [100%]
  ============================= 8 passed in 14.52s ==============================
  ```

---

## 7. Validation Status
- **Tested & Passed:** 
  - Dependency imports (`torch`, `scipy`, `sklearn`, `pytest`).
  - Model forward pass, hook attachment, activation caching, memory freeing.
  - Invariance of forward logits with active hooks.
- **Untested / Next:** Bit-level fault injection engine and ground-truth consequence metrics.

---

## 8. Known Bugs & Limitations
- Current `HookedResNet18` weights are randomly initialized if `pretrained=False`. For subsequent CIFAR-10 fault sensitivity experiments, standard pre-trained CIFAR-10 checkpoints will be used to ensure meaningful class boundary margins.

---

## 9. Decisions Made
1. **Stem Adaptation:** Adopted $3 \times 3$ stride-1 stem over upsampling to $224 \times 224$ to preserve CIFAR-10 efficiency.
2. **On-the-fly State Feature Extraction:** Retaining full 4D activation tensors during batch processing is restricted to ground-truth fault injection passes; clean execution-state feature extraction runs on-the-fly to prevent GPU out-of-memory errors.

---

## 10. Research Implications
The foundation model harness is mathematically verified. Clean execution-state features ($\Phi_{\text{state}}$) can now be extracted deterministically during clean inference.

---

## 11. Reproducibility Instructions
To reproduce the test results on Windows:
```powershell
cd c:\Users\Bhavesh\OneDrive\Desktop\final_year
python -m pytest tests/test_model.py -v
```

---

## 12. Next Task & Acceptance Criteria
- **Task 2: In-Place Bit-Level Fault Injector & Outcome Metrics Library**
  - **Dependencies:** Task 1 completed (Clean model & hooks ready).
  - **Deliverables:**
    1. `src/fault_injection.py`: In-place IEEE 754 single-precision floating-point bit flip using `torch.bitwise_xor` on integer views.
    2. `src/outcome_metrics.py`: Mathematical outcome metrics ($D_\infty$, $D_{\text{rel}}$, top-1 label flip, non-finite checks, composite harm).
    3. `tests/test_fault_injection.py`: Automated tests verifying bit flips across sign (bit 31), exponent (bits 23–30), and mantissa (bits 0–22).
    4. `tests/test_outcomes.py`: Automated tests verifying metric calculations, division by zero stabilization ($\epsilon=10^{-7}$), and NaN/Inf detection.
  - **Acceptance Criteria:**
    - 100% of tests in `tests/test_fault_injection.py` and `tests/test_outcomes.py` pass.
    - Bit flip on FP32 `1.0` (sign bit 31) results in `-1.0`.
    - Non-finite check reliably flags NaN and Inf.

---

## 13. Questions for ChatGPT Research Advisor
1. **Fault Injection Strategy:** When evaluating ground-truth conditional consequence across an activation tensor, should we inject faults strictly post-ReLU (where non-negativity applies and many activations are zero), or also explore pre-ReLU activations?
2. **Bit Sampling Distribution:** For the offline training dataset, should we sample uniformly across all 32 bit positions, or use stratified sampling across sign (1 bit), exponent (8 bits), and mantissa (23 bits) to avoid overwhelming the dataset with benign mantissa bit flips?
