# ChatGPT Research Advisor Handoff

**Session/Task:** Task 0 — Workspace Initialization, Governance Setup, & Environment Audit  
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
- **What Works:** Clean directory structure, Git version control, configuration schema (`configs/baseline.yaml`), GPU environment verified (RTX 3050, PyTorch 2.11+CUDA).
- **What Does Not:** The global Python environment has an ABI conflict between `numpy==2.2.6` and `scipy==1.11.4` / `scikit-learn==1.7.1` (importing sklearn fails).
- **What Remains Incomplete:** Experimental source modules (`src/`), test suite (`tests/`), and data pipelines. All code is currently staged for Task 1 pending advisor alignment.

---

## 3. Task Completed
- Inspected the local workspace and confirmed it was completely empty (no legacy files existed).
- Initialized Git repository and set up standard research repository tree.
- Authored the complete governance documentation suite (`RESEARCH_QUESTION.md`, `METHODS_AND_METRICS.md`, `EXPERIMENT_REGISTRY.md`, `IMPLEMENTATION_LOG.md`, `DECISIONS_AND_FAILURES.md`, `PROJECT_CONTEXT.md`).
- Established `requirements.txt` with pinned versions.
- Audited the host hardware and runtime environment.

---

## 4. Implementation Details
- **Repository Tree:**
  ```
  c:\Users\Bhavesh\OneDrive\Desktop\final_year\
  ├── configs/baseline.yaml
  ├── requirements.txt
  ├── .gitignore
  ├── README.md
  ├── PROJECT_STATE.md
  ├── experiments/README.md
  ├── artifacts/README.md
  └── docs/
      ├── RESEARCH_QUESTION.md
      ├── METHODS_AND_METRICS.md
      ├── EXPERIMENT_REGISTRY.md
      ├── IMPLEMENTATION_LOG.md
      ├── DECISIONS_AND_FAILURES.md
      ├── PROJECT_CONTEXT.md
      └── CHATGPT_HANDOFF.md
  ```
- **Configuration Schema (`configs/baseline.yaml`):**
  Defines seed (`42`), architecture (`resnet18`), dataset (`cifar10`), FP32 bit positions (sign, exponent, mantissa), outcome metrics (logit disturbance, top-1 flip, non-finite check), and feature partitions.

---

## 5. Scientific Rationale
- **Zero Fabrication Policy:** Since previous notebooks (0–5), Exp 2B CSV, and PDFs were missing, no prior numerical findings were retained as "established." Rebuilding from first principles ensures that all future findings are reproducible and auditable.
- **Three-Tier Feature Hierarchy:** Separating features into Static, Input-Level, and Clean Execution-State is necessary to evaluate the exact incremental value of execution-state conditioning via nested models ($M_{\text{static}} \subset M_{\text{static+input}} \subset M_{\text{static+input+state}}$).

---

## 6. Experimental Evidence
- **Environment Audit Command Output:**
  - Python version: `3.10.11`
  - PyTorch version: `2.11.0+cu128` (CUDA available: `True`)
  - Torchvision version: `0.26.0+cu128`
  - Accelerator: `NVIDIA GeForce RTX 3050 Laptop GPU`
  - SciPy/Sklearn status: `ImportError: numpy.core.multiarray failed to import` under NumPy 2.2.6.

---

## 7. Validation Status
- **Tested & Verified:** Workspace emptiness, Git initialization, file creation, GPU presence.
- **Untested / Staged:** PyTorch forward hooks, bit-level fault injector, consequence estimation, policy evaluation.

---

## 8. Known Bugs & Limitations
- **NumPy 2.x ABI Breakage:** Before running ML estimators with Scikit-Learn or SciPy, NumPy must be downgraded to `<2.0.0` (e.g. `numpy==1.26.4`), or a clean dedicated virtual environment must be used.
- **Hardware Constraint:** NVIDIA GeForce RTX 3050 Laptop GPU has 4GB VRAM. Batch sizes for fault profiling must be managed (e.g. batch size 64) to prevent CUDA out-of-memory errors.

---

## 9. Decisions Made
1. Re-initialize pipeline cleanly rather than reconstructing unverified historical numbers.
2. In-place PyTorch tensor view reinterpretation (`view(torch.int32)`) selected over CPU round-trips for bit-level injection.
3. Imposed disjoint splitting by both input sample ID and fault coordinates to guarantee zero leakage.

---

## 10. Research Implications
At this stage, the project is purely structural and methodological. No empirical claims are made regarding whether execution-state features provide predictive power. The null hypotheses ($H_{0, \text{pred}}$ and $H_{0, \text{policy}}$) remain the default assumption.

---

## 11. Reproducibility Instructions
To verify the initial setup on Windows PowerShell:
```powershell
cd c:\Users\Bhavesh\OneDrive\Desktop\final_year
python --version
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
git status
```

---

## 12. Next Task & Acceptance Criteria
- **Task 1: Environment Stabilization & Foundation Model Hooks (`src/model.py`, `tests/test_model.py`)**
  - **Dependencies:** User and Advisor approval of the minimal experiment sequence.
  - **Acceptance Criteria:**
    1. Python environment resolves NumPy to `<2.0.0` with clean imports of `torch`, `scipy`, and `sklearn`.
    2. ResNet-18 loads cleanly and evaluates a dummy/sample CIFAR-10 batch.
    3. Forward hooks successfully capture intermediate activation tensors from `layer1`, `layer2`, `layer3`, and `layer4` without memory leaks.
    4. Automated test suite (`pytest`) runs and passes 100% of forward hook assertions.

---

## 13. Questions for ChatGPT Research Advisor
1. **Consequence Estimator Selection:** For evaluating the incremental predictive value ($\Delta \text{AUROC}$), do you recommend beginning with a penalized Logistic Regression (for interpretable feature coefficients) or a non-linear gradient-boosted tree / small MLP?
2. **Harm Event Definition:** In defining composite harm $Y$, would you recommend treating top-1 class flips and top-2 margin collapses as separate prediction targets, or combining them into an ordinal/binary composite index from the outset?
3. **Activation Hook Granularity:** In ResNet-18, is it preferable to extract execution-state features at the output of each residual stage (`layer1`, `layer2`, `layer3`, `layer4`), or inside individual residual blocks (`conv1` vs post-addition)?
