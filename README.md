# Execution-State-Conditioned Verification Scheduling for Neural Network Memory

> **Final-Year B.E. Artificial Intelligence & Data Science Research Project**  
> **Hardware Target:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA 12.8) | **Framework:** PyTorch 2.11.0+cu128  
> **Benchmark:** Pre-trained ResNet-18 on Genuine CIFAR-10 (`94.60%` clean accuracy) | **Test Suite:** 32/32 Passing (`pytest`)

---

## 1. Overview & Scientific Premise

Deep Neural Networks (DNNs) store weights and intermediate activation tensors in volatile physical memory (SRAM/DRAM) during inference. Hardware disturbances—such as thermal noise, near-threshold voltage scaling, or particle strikes—can induce transient single-event upsets (bit flips) in activation tensors. Their empirical consequences range from zero observable output change to catastrophic prediction-label flips or non-finite logits ($\text{NaN}/\infty$).

Continuous full redundancy (e.g., Dual/Triple Modular Redundancy) doubles or triples compute and energy cost, while static layer protection ignores runtime variation across inputs. This project investigates whether lightweight **clean execution-state features** captured during normal inference can inform selective verification scheduling under an explicit empirical residual-harm constraint ($\gamma$).

### Core Research Question
> **Can clean execution-state information improve prediction of conditional fault consequence beyond static and input-level vulnerability information, and can this additional information reduce verification cost under a fixed empirical residual-harm constraint?**

---

## 2. Experimental Architecture

```mermaid
flowchart LR
    A["Clean Input x"] --> B["Clean Forward Pass (ResNet-18)"]
    B --> C["Clean Logits y_clean"]
    B --> D["Feature Extraction (Static + Input + Clean State)"]

    subgraph Offline Ground-Truth Evaluation
        B -.-> E["Controlled FP32 Bit Flip"]
        E --> F["Downstream Forward Pass"]
        F --> G["Corrupted Logits y_corrupt"]
        C & G --> H["Measured Fault Consequence (Composite Harm Y)"]
    end

    D --> I["Consequence Estimator f_hat(x, l)"]
    I --> J["Validation-Calibrated Scheduler (Constraint: Residual Harm <= gamma)"]
    J --> K["Held-Out Policy Evaluation (Verification Cost vs. Residual Harm)"]
```

### Methodology Highlights
- **IEEE 754 FP32 Bit-Flip Engine (`src/fault_injection.py`):** In-place GPU bit manipulation across sign (`b31`), exponent (`b23–b30`), and mantissa (`b0–b22`) bits on residual block activations (`layer1`–`layer4`).
- **Pre-Fault Feature Hierarchy (`src/feature_extraction.py`, `src/consequence_model.py`):** Strictly non-leaked pre-fault features split across three tiers:
  - **Static:** `layer_depth_index`, `layer_parameter_count`, `tensor_element_count`, `weight_frobenius_norm`
  - **Input-Level:** `clean_top1_confidence`, `clean_top1_top2_margin`, `clean_predictive_entropy`, `input_frobenius_norm`
  - **Clean Execution State:** `clean_activation_l2_norm`, `clean_activation_variance`, `clean_activation_sparsity_ratio`, `clean_activation_max_abs`, `clean_activation_saturation_ratio`
- **Zero-Leakage Splitting & Conservative Calibration (`src/policy_evaluation.py`):** Disjoint sample-level `train / val / test` splits ($70\% / 15\% / 15\%$), validation threshold calibration with safety factor $0.80 \times \gamma$, and Wilson score 95% confidence intervals.

---

## 3. Verified Empirical Results

Two distinct, reconciled experimental campaigns are included in this repository (see `docs/FINAL_EVIDENCE_RECONCILIATION.md` for full audit details):

### A. Primary Benchmark (`EXP_001`–`EXP_004`: 2,000 Injections on 500 CIFAR-10 Images)
*Executed via `experiments/run_experiment.py` (`python main.py`):*
- **Clean Baseline (`EXP_001`):** **94.60%** clean accuracy ($473/500$), mean top-1 confidence `0.9828`, mean top-1/top-2 margin `0.9694`.
- **Fault Profiling (`EXP_002`):** **1.95%** overall harm rate ($39/2,000$). Exponent bit flips caused **100% of all harmful faults** ($5.76\%$, $39/677$); sign ($0/664$) and mantissa ($0/659$) flips produced `0.00%` harm. Layer harm rates: `layer1` `3.55%`, `layer2` `1.02%`, `layer3` `0.78%`, `layer4` `2.44%`.
- **Incremental Predictive Value (`EXP_003`):**
  - Static (non-leaked): `AUROC = 0.7897`, `AUPRC = 0.0846`, `Brier = 0.2317`
  - Static + Input: `AUROC = 0.6681`, `AUPRC = 0.0864`, `Brier = 0.2208`
  - Static + Input + State: `AUROC = 0.6457`, `AUPRC = 0.0660`, `Brier = 0.2135`
  - State over Static + Input: $\Delta\text{AUROC} = -0.0224$ ($95\%\text{ CI}: [-0.0901, +0.0531]$, $p = 0.750$).
- **Policy Evaluation at $\gamma = 0.20$ (`EXP_004`, 300 test candidates, 10 test harms):**
  - **State-Conditioned (Proposed):** **61.67%** verification cost ($185/300$) at **20.00%** residual harm ($2/10$, satisfied).
  - **Static + Input Baseline:** **71.67%** verification cost ($215/300$) at **10.00%** residual harm ($1/10$, satisfied).
  - **Uniform Random:** **77.67%** verification cost ($233/300$) at **20.00%** residual harm ($2/10$, satisfied).

### B. Scaled Rigorous Statistical Validation (`EXP_005`–`EXP_007`: 4,000 Injections on 1,000 CIFAR-10 Images)
*Executed via `scripts/run_rigorous_validation_suite.py`:*
- **Exponent-Enriched Stratified Sampling:** $50\%$ exponent ($1,961$), $25\%$ sign ($1,004$), $25\%$ mantissa ($1,035$) with inverse propensity weights, capturing **107** harmful events ($2.675\%$ raw; **1.31%** unbiased survey-weighted population harm rate).
- **6-Tier Feature Ablations & Clustered Bootstrap (`EXP_007`):** State-only `AUROC = 0.6380`, Static + Input `0.6191`, Static-only `0.6154`, All features `0.5890` ($\Delta\text{AUROC} = -0.0301$, $p = 0.811$).
- **Multi-Seed Stability (`EXP_006`, seeds `42, 101, 202, 303, 404`):** Mean $\Delta\text{AUROC} = +0.0036$ ($\text{std} = 0.0389$).
- **Policy Evaluation at $\gamma = 0.10$ (`EXP_005`, 600 test candidates, 13 test harms):** Static + Input **78.83%** cost ($473/600$) and State-Conditioned **79.67%** cost ($478/600$), both holding test residual harm to **7.69%** ($1/13$).

---

## 4. Repository Structure

```text
final_year/
├── main.py                                   # CLI entrypoint: tests, 2,000-injection pipeline, ASCII dashboard
├── run.py                                    # Short alias for main.py
├── requirements.txt                          # Pinned Python dependencies (numpy<2.0.0)
├── configs/
│   └── baseline.yaml                         # Central schema for model, fault model, features, and budgets
├── data/
│   └── cifar10_test.parquet                  # Official CIFAR-10 test split (10,000 photographic images)
├── models/
│   └── resnet18_cifar10.pth                  # Pre-trained ResNet-18 weights (edadaltocg/resnet18_cifar10)
├── src/
│   ├── model.py                              # HookedResNet18 with CIFAR-10 stem & activation capture
│   ├── fault_injection.py                    # In-place IEEE 754 FP32 bit-flip engine
│   ├── outcome_metrics.py                    # Logit disturbance (D_inf, D_rel), label flip, non-finite, harm Y
│   ├── feature_extraction.py                 # Feature dataset builder & disjoint sample-level splitter
│   ├── consequence_model.py                  # Nested consequence estimators, ECE, clustered bootstrap
│   ├── policy_evaluation.py                  # Validation-calibrated schedulers & Wilson 95% CIs
│   └── statistical_analysis.py               # Hypothesis testing & summary reporting helpers
├── experiments/
│   ├── README.md
│   └── run_experiment.py                     # End-to-end EXP_001–EXP_004 pipeline runner
├── scripts/
│   ├── priority1_reproduce_and_validate.py   # Checkpoint & baseline reproduction sanity checks
│   ├── run_rigorous_validation_suite.py      # 4,000-injection EXP_005–EXP_007 statistical validation suite
│   ├── generate_project_overview_pdf.py      # Builds PROJECT_OVERVIEW_REPORT.pdf
│   ├── generate_rigorous_validation_pdf.py   # Builds RIGOROUS_STATISTICAL_VALIDATION_REPORT.pdf
│   └── generate_comprehensive_student_guide_pdf.py # Builds PROJECT_COMPREHENSIVE_STUDENT_GUIDE.pdf
├── tests/
│   ├── test_model.py
│   ├── test_fault_injection.py
│   ├── test_outcomes.py
│   ├── test_consequence_model.py
│   ├── test_policy_constraints.py
│   └── test_experiment_pipeline.py           # 32 automated unit & integration tests
├── artifacts/
│   ├── raw_per_injection_records_4000.parquet
│   ├── raw_per_injection_records_4000.csv
│   ├── plots/                                # Pareto curves, correlation matrix, threshold stability plots
│   └── summaries/                            # exp_001..exp_007 JSON summaries & overall_executive_summary.json
├── frontend/                                 # React + Vite interactive dashboard source (builds singlefile bundle)
├── dashboard.html                            # Standalone interactive web showcase dashboard
├── index.html                                # Web entrypoint
├── PROJECT_MASTER_DOCUMENT.md                # Consolidated capstone reference document
├── PROJECT_STATE.md                          # Live project status and verified metrics
├── PROJECT_OVERVIEW_REPORT.pdf               # Generated overview PDF report
├── RIGOROUS_STATISTICAL_VALIDATION_REPORT.pdf# Generated validation PDF report
├── PROJECT_COMPREHENSIVE_STUDENT_GUIDE.pdf   # Student walkthrough PDF guide
└── docs/                                     # Formal research reports, audits, defense slides, and runbooks
```

---

## 5. Environment & Installation

### Verified Environment
- **OS:** Windows 11 (64-bit)
- **Python:** `3.10.11`
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA `12.8`)
- **Core Packages:** `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `numpy==1.26.4`, `scipy==1.11.4`, `scikit-learn==1.7.1`, `pandas==2.2.3`, `pyarrow==19.0.1`, `pytest==9.1.1`

### Setup
```powershell
pip install -r requirements.txt
```
> **Important:** Keep `numpy<2.0.0` (e.g., `1.26.4`) to avoid C-API ABI incompatibility with `scipy==1.11.4` and `scikit-learn==1.7.1`.

### Verify Data & Checkpoint Integrity (Optional)
```powershell
Get-FileHash models\resnet18_cifar10.pth, data\cifar10_test.parquet -Algorithm SHA256 | Format-List
```

---

## 6. Usage & Reproduction Commands

Run all commands from the repository root:

### 1. Run Automated Test Suite (32 Tests)
```powershell
python -m pytest tests/ -v
```

### 2. Run Primary Pipeline (`EXP_001`–`EXP_004`, 2,000 Injections)
```powershell
# Runs pytest + 2,000 GPU injections (500 images x 4) + prints summary dashboard
python main.py

# Quick synthetic smoke test (without overwriting production artifacts)
python experiments/run_experiment.py --num-samples 20 --injections-per-sample 2 --batch-size 10 --use-synthetic --random-seed 42 --output-dir ./artifacts_test

# Display the ASCII summary dashboard from existing artifacts
python main.py --only-dashboard
```

### 3. Run Rigorous Statistical Validation Suite (`EXP_005`–`EXP_007`, 4,000 Injections)
```powershell
python scripts/run_rigorous_validation_suite.py --num-samples 1000 --injections-per-sample 4 --batch-size 64 --seed 42
```

### 4. Launch Interactive Web Showcase Dashboard
```powershell
python main.py --web
```
*(Or open `dashboard.html` / `index.html` directly in a browser. To rebuild the React dashboard bundle from source, run `npm install` and `npm run build` inside `frontend/`.)*

---

## 7. Key Documentation

- [`PROJECT_STATE.md`](PROJECT_STATE.md) — Current project phase, component status, and verified benchmarks
- [`PROJECT_MASTER_DOCUMENT.md`](PROJECT_MASTER_DOCUMENT.md) — Complete capstone thesis reference, math formulation, and viva Q&A
- [`docs/FINAL_EVIDENCE_RECONCILIATION.md`](docs/FINAL_EVIDENCE_RECONCILIATION.md) — Audit reconciling the 2,000-injection and 4,000-injection campaigns
- [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md) — Checksums, package pins, and step-by-step operator runbook
- [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md) — Formal academic paper draft
- [`docs/DEFENSE_SLIDES.md`](docs/DEFENSE_SLIDES.md) — 14-slide defense presentation script and Q&A
