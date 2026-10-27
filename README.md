# Execution-State-Conditioned Verification Scheduling for Neural Network Memory

> **Provisional Working Title**  
> Final-Year B.E. Artificial Intelligence & Data Science Research Project

---

## 1. Project Overview & Scientific Premise

Deep Neural Networks (DNNs) store weights and intermediate activation tensors in volatile physical memory (SRAM/DRAM) during inference. Physical disturbances (e.g., thermal fluctuations, voltage scaling, cosmic rays) can trigger single-event upsets (bit flips) in these tensors. The empirical consequences of these faults vary widely: from zero observable output deviation, to modest numerical perturbation, to fatal prediction-label flips or non-finite outputs ($\text{NaN}/\infty$).

Complete memory protection (e.g., continuous DMR/TMR or full parity/ECC recomputation) incurs heavy latency and energy overheads. Static selective protection (protecting specific sensitive layers) and input-dependent protection (protecting based on input uncertainty or margins) already exist in literature.

### Core Research Question
> **Can clean execution-state information improve prediction of conditional fault consequence beyond static and input-level vulnerability information, and can this additional information reduce verification cost under a fixed empirical residual-harm constraint?**

*Note: This is an experimental scientific hypothesis to be proven or disproven empirically, not an established assumption.*

---

## 2. Workspace Status & Integrity Protocol

Earlier preliminary notebooks (Experiments 0–5), experimental CSVs (e.g., Exp 2B), and historical synopsis PDFs are **not present** in this workspace. In strict adherence to scientific integrity:
1. Historical numerical findings are treated as **unverified historical observations** until independently reproduced.
2. No legacy raw measurements are fabricated or simulated.
3. Every component in this repository is built cleanly with automated unit tests, strict data isolation, and machine-readable execution logs.

---

## 3. Experimental Architecture

The experimental pipeline cleanly delineates:
```mermaid
flowchart LR
    A["Clean Input x"] --> B["Clean Forward Pass (ResNet-18)"]
    B --> C["Clean Logits y_clean"]
    B --> D["Feature Extraction\n(Static + Input + Clean State)"]
    
    subgraph Offline Ground-Truth Evaluation
        B -.-> E["Controlled Bit Flip (IEEE 754 FP32)"]
        E --> F["Corrupted Forward Pass"]
        F --> G["Corrupted Logits y_corrupt"]
        C & G --> H["Measured Fault Consequence (Harm Metric)"]
    end

    D --> I["Consequence Estimator f_hat(x, l, b)"]
    I --> J["Verification Scheduler\n(Budget Constraint: Residual Harm <= gamma)"]
    J --> K["Offline Policy Evaluation\n(Verification Cost vs. Residual Harm)"]
```

---

## 4. Repository Structure

```
Execution-State-Conditioned-Memory-Verification/
├── README.md                           # Project introduction & high-level specification
├── PROJECT_STATE.md                    # Live operational status, what works, what is untested
├── requirements.txt                    # Pinned and compatible project dependencies
├── main.py                             # Root execution entrypoint & CLI dashboard runner
├── run.py                              # Convenient short alias
├── dashboard.html                      # Interactive Web-based showcase demo & dashboard
├── configs/
│   └── baseline.yaml                   # Central configuration schema for data, models, & faults
├── src/                                # Core experimental source modules (proposed)
│   ├── model.py                        # ResNet-18 clean forward hooks & activation capture
│   ├── fault_injection.py              # Bit-level IEEE 754 floating-point fault injector
│   ├── outcome_metrics.py              # Logit disturbance, label flip, non-finite checks
│   ├── feature_extraction.py           # Static, input-level, and clean execution-state features
│   ├── consequence_model.py            # Estimators predicting fault consequence
│   ├── policy_evaluation.py            # Budget-constrained scheduling & cost curves
│   └── statistical_analysis.py         # Incremental value tests & confidence intervals
├── tests/                              # Automated test suite (pytest)
│   ├── test_fault_injection.py         # Validates exact bit manipulation & tensor mutations
│   ├── test_outcomes.py                # Tests metric calculations against edge cases
│   └── test_policy_constraints.py      # Verifies budget enforcement and non-leakage
├── experiments/                        # Execution run scripts & protocols
│   └── README.md
├── artifacts/                          # Machine-readable output logs & reports
│   └── README.md
└── docs/                               # Formal research & advisory documentation
    ├── RESEARCH_QUESTION.md            # Detailed formal hypothesis & literature boundaries
    ├── METHODS_AND_METRICS.md          # Mathematical formulas, fault model, & baselines
    ├── EXPERIMENT_REGISTRY.md          # Permanent log of all attempted & completed runs
    ├── IMPLEMENTATION_LOG.md           # Granular audit log of all engineering tasks
    ├── DECISIONS_AND_FAILURES.md       # Architectural decisions, trade-offs, and negative results
    ├── CHATGPT_HANDOFF.md              # Mandatory synchronization document for ChatGPT advisor
    └── PROJECT_CONTEXT.md              # Concise, durable project snapshot
```

---

## 5. Environment & Reproduction Requirements

- **Operating System:** Windows 11 (64-bit)
- **Python Version:** Python 3.10.11
- **Hardware Detected:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA 12.8 compatible)
- **Framework:** PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128

### Dependency Setup Note
NumPy must be pinned to `<2.0.0` (recommended: `1.26.4`) to maintain ABI compatibility with `scipy==1.11.4` and `scikit-learn==1.7.1` on this machine.

---

## 6. How to Run the Project & Showcase Demo

### Option A: Open the Interactive Web-Based Demo (For Teachers & Teammates)
To open the graphical, interactive browser-based demonstration dashboard:
```powershell
python main.py --web
```
*(Or simply double-click `dashboard.html` in your file explorer to open it in Chrome / Edge!)*

### Option B: Execute the End-to-End Pipeline via Terminal
```powershell
# Run the complete project (tests + 2,000 GPU injections + ASCII dashboard)
python main.py

# Or quickly view the results summary dashboard without re-running:
python main.py --only-dashboard

# Run the 32-test regression suite:
python -m pytest tests/ -v
```

---

## 7. Research Governance & Documentation Policy
Every single engineering change or experimental run requires updating:
1. `PROJECT_STATE.md` (live state)
2. `docs/IMPLEMENTATION_LOG.md` (task audit)
3. `docs/CHATGPT_HANDOFF.md` (self-contained advisory handoff)
4. `docs/PROJECT_CONTEXT.md` (durable context snapshot)
