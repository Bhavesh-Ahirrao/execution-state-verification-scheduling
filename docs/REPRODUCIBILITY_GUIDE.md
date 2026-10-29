# Experimental Reproducibility Guide

**Project:** *Execution-State-Conditioned Verification Scheduling for Neural Network Memory*  
**Document:** Complete Environment Setup, Checkpoint Hashes, and Step-by-Step Operator Runbook  
**Date:** October 2026  

---

## 1. System & Hardware Specifications

The benchmarks and test suites were validated on the active development environment with the following hardware and operating system parameters:

| Parameter | Specification |
| :--- | :--- |
| **Operating System** | Microsoft Windows 11 Home / Pro (win32, x86_64) |
| **GPU Hardware** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dedicated VRAM** | 4,096 MB GDDR6 |
| **CUDA Capability** | Compute Capability 8.6 (Ampere) |
| **CUDA Driver / Runtime** | CUDA 12.8 (`torch.version.cuda == '12.8'`) |
| **Host System Memory** | 16 GB DDR4/DDR5 |
| **Primary Storage** | NVMe PCIe SSD |

---

## 2. Software Dependencies & Environment Locking

To guarantee numerical reproducibility and prevent binary ABI incompatibilities, dependencies must adhere to the versions specified in [`requirements.txt`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/requirements.txt):

```
torch>=2.0.0
torchvision>=0.15.0
numpy<2.0.0
scipy>=1.10.0
scikit-learn>=1.3.0
pandas>=2.0.0
pyyaml>=6.0
matplotlib>=3.7.0
pytest>=7.0.0
pyarrow>=12.0.0
pillow>=9.5.0
```

### Exact Verified Package Versions:
- **Python:** `3.10.11` (64-bit)
- **PyTorch:** `2.11.0+cu128`
- **NumPy:** `1.26.4`  
  *(Critical Notice: NumPy must remain pinned to `<2.0.0`. Installing NumPy 2.x breaks binary compatibility with SciPy 1.11.4 and Scikit-Learn 1.7.1 in this environment).*
- **SciPy:** `1.11.4`
- **Scikit-Learn:** `1.7.1`
- **PyTest:** `9.1.1`
- **Pandas:** `2.2.3`
- **PyArrow:** `19.0.1`
- **Pillow:** `10.4.0`

---

## 3. Data & Model Checkpoint Provenance (Cryptographic Hashes)

Before executing experiments, verify that model weights and evaluation parquet datasets match the exact SHA-256 cryptographic hashes:

```powershell
Get-FileHash models\resnet18_cifar10.pth, data\cifar10_test.parquet -Algorithm SHA256 | Format-List
```

| File Path | File Size | SHA-256 Checksum | Provenance / Source |
| :--- | :--- | :--- | :--- |
| [`models/resnet18_cifar10.pth`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/models/resnet18_cifar10.pth) | 44,774,261 bytes (44.7 MB) | `F656242526B567DBD46857276ACBCFCB4EE74A7F8A7AE5E56557B7E8FA5D914A` | Hugging Face Hub: `edadaltocg/resnet18_cifar10` |
| [`data/cifar10_test.parquet`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/data/cifar10_test.parquet) | 23,940,850 bytes (23.9 MB) | `841389E6F2D64F28BF17310E430AEBAC20EC3BA611A3C5E231DC93C645CE84DE` | Official CIFAR-10 test split (10,000 photographic images) |
| `data/cifar-10-python.tar.gz` | 655,360 bytes (640 KB) | `52C43CC477217E0138D187C7C600673885E73EF1F8B9199AA8DF583485EEAF1F` | Truncated historical download attempt (ignored by loader) |

---

## 4. Execution Commands & Runbook

All commands must be executed from the repository root:
```powershell
cd C:\Users\Bhavesh\OneDrive\Desktop\final_year
```

### 4.1 Automated Regression Testing (32 Unit & Integration Tests)
Executes the full automated unit and integration regression test suite:
```powershell
python -m pytest tests/ -v
```
- **Expected Outcome:** `32 passed in ~65s`
- **Test Modules Covered:**
  - `tests/test_model.py`: Architecture stem dimensions, forward hooks, clean logit invariance, execution-state statistics, memory deallocation.
  - `tests/test_fault_injection.py`: Bit categorization, sign negation, exponent $\pm\infty$ overflow, mantissa perturbation, spatial coordinate isolation.
  - `tests/test_outcomes.py`: $D_\infty$, $D_{\text{rel}}$, label flip logic, non-finite checks, composite harm $Y$.
  - `tests/test_consequence_model.py`: Tabular record packaging, disjoint sample splitting (zero-leakage), estimator fitting, bootstrap $\Delta\text{AUROC}$.
  - `tests/test_policy_constraints.py`: Verification cost, residual harm formulas, all 5 policies, Pareto evaluation.
  - `tests/test_experiment_pipeline.py`: Miniature end-to-end integration test.

### 4.2 Full 2,000-Injection Experimental Benchmark
To execute the complete research benchmark on the NVIDIA RTX 3050 Laptop GPU:
```powershell
python experiments/run_experiment.py --num-samples 500 --injections-per-sample 4 --batch-size 64 --random-seed 42
```
- **Random Seed:** `42`
- **Total Inferences:** `500` genuine photographic CIFAR-10 images
- **Injections per Sample:** `4` (1 per stage across layers 1–4)
- **Total Injections:** `2,000` controlled single-precision bit flips
- **Runtime:** Approximately $4$ to $5$ minutes on an RTX 3050 GPU.
- **Output Artifacts Produced:**
  - `artifacts/summaries/exp_001_clean_baseline.json`
  - `artifacts/summaries/exp_002_fault_summary.json`
  - `artifacts/summaries/exp_003_predictive_value.json`
  - `artifacts/summaries/exp_004_pareto_results.json`
  - `artifacts/summaries/overall_executive_summary.json`
  - `artifacts/plots/exp_004_pareto_curve.png`

### 4.3 Lightweight Quick-Run (Miniature / Synthetic Mode)
To verify the end-to-end pipeline in under 15 seconds without modifying production artifacts:
```powershell
python experiments/run_experiment.py --num-samples 20 --injections-per-sample 2 --batch-size 10 --use-synthetic --random-seed 42 --output-dir ./artifacts_test
```

### 4.4 Top-Level Console Dashboard Entrypoint
To view the ASCII executive summary dashboard from existing serialized artifacts:
```powershell
python main.py --only-dashboard
```
Or use the shortcut alias:
```powershell
python run.py --only-dashboard
```

### 4.5 Live Web Showcase Demo
To launch the interactive graphical web demonstration on port 8000:
```powershell
python main.py --web
```
Or open a browser directly to:
```
http://localhost:8000/
```

---

## 5. Artifact Registry & Checksums

| Artifact Path | Description | Key Metric Transcribed |
| :--- | :--- | :--- |
| [`artifacts/summaries/exp_001_clean_baseline.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_001_clean_baseline.json) | Clean inference baseline metrics on 500 samples | Clean Accuracy: **$94.60\%$**, Confidence: $0.9828$, Margin: $0.9694$ |
| [`artifacts/summaries/exp_002_fault_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_002_fault_summary.json) | Profiling summary across 2,000 bit flips | Exponent Harm: **$5.76\%$** (100% share), Sign Harm: $0.0\%$, Mantissa Harm: $0.0\%$ |
| [`artifacts/summaries/exp_003_predictive_value.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_003_predictive_value.json) | Nested consequence model metrics & bootstrap tests | Static AUROC: **$0.7897$**, State AUROC: $0.6457$, $\Delta\text{AUROC} = -0.0224$ ($p = 0.750$) |
| [`artifacts/summaries/exp_004_pareto_results.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/exp_004_pareto_results.json) | Verification policy costs and residual harm across $\gamma$ | Proposed at $\gamma = 0.20$: Cost **$61.67\%$**, Harm **$20.00\%$** (Zero Violations) |
| [`artifacts/summaries/overall_executive_summary.json`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/summaries/overall_executive_summary.json) | Master JSON aggregator combining all 4 experiments | All serialized experiment outputs |
| [`artifacts/plots/exp_004_pareto_curve.png`](file:///c:/Users/Bhavesh/OneDrive/Desktop/final_year/artifacts/plots/exp_004_pareto_curve.png) | High-resolution publication Pareto frontier plot | PNG plot (8x5 inches, 200 DPI) |

---

## 6. Known Reproducibility Pitfalls & Technical Defenses

1. **NumPy 2.0 Incompatibility:**  
   If `pip install --upgrade numpy` is run, NumPy will update to 2.x, causing immediate binary ABI crashes with `scipy` and `sklearn`. Pin strictly to `numpy==1.26.4`.
2. **PyTorch Signed Integer Bit 31 Overflow:**  
   In Python, `1 << 31` evaluates to $+2147483648$, which causes an overflow error when passed to `torch.tensor(..., dtype=torch.int32)`. The injector defensively passes `-2147483648` for bit 31, adhering to two's complement integer standards.
3. **Windows PowerShell CP1252 Character Encoding:**  
   Standard Windows PowerShell environments default to the legacy `cp1252` encoding. Unicode border characters (e.g. `│`, `─`, `┌`) raise `UnicodeEncodeError`. The CLI dashboard uses standard ASCII characters (`+`, `-`, `|`).
4. **Torchvision CIFAR-10 Download Rate-Limiting:**  
   Downloading CIFAR-10 from the official University of Toronto server via `torchvision.datasets.CIFAR10(download=True)` frequently hangs or drops to <70 kB/s. The repository avoids remote download by loading directly from `data/cifar10_test.parquet`.
5. **Single-Class Subsets in Logistic Regression:**  
   On very small subsets (e.g. 20-sample integration test), `y_train` may contain zero positive harmful events. `ConsequenceEstimator.fit()` implements a defensive class check that intercepts single-class splits and safely emits uniform probabilities.
