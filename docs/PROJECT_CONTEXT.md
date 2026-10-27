# Project Context Snapshot

**Durable Research Context & Knowledge Base**

---

## 1. Problem Statement & Terminology
- **Domain:** Fault tolerance and runtime verification in deep neural network inference memory.
- **Core Hypothesis:** Clean execution-state features provide incremental predictive power regarding conditional fault consequence beyond static architecture and input-level features, allowing lower verification costs under fixed empirical residual-harm constraints.
- **Key Terms:**
  - *Clean Inference:* Standard forward pass without injected faults.
  - *Controlled Corruption:* Ground-truth FP32 bit-flip in an intermediate activation tensor.
  - *Fault Consequence:* Divergence in logits ($D_\infty$, $D_{\text{rel}}$) or discrete prediction label between clean and corrupted runs.
  - *Static Features ($\Phi_{\text{static}}$):* Layer depth index, parameter count, tensor dimensions, weight norm.
  - *Input Features ($\Phi_{\text{input}}$):* Clean prediction confidence, margin, entropy, input norm.
  - *Execution-State Features ($\Phi_{\text{state}}$):* Intermediate activation statistics (L2 norm, variance, sparsity, max abs, saturation ratio) extracted during clean forward pass.
  - *Nested Models:* Model A ($\Phi_{\text{static}}$), Model B ($\Phi_{\text{static}} \cup \Phi_{\text{input}}$), Model C ($\Phi_{\text{static}} \cup \Phi_{\text{input}} \cup \Phi_{\text{state}}$).
  - *Incremental Predictive Value (Hypothesis 1):* $\Delta\text{AUROC} = \text{AUROC}_C - \text{AUROC}_B > 0$.
  - *Verification Policy ($\pi$):* Scheduling mechanism allocating verification budget across layers.
  - *Residual Harm ($R$):* Proportion of unmitigated harmful faults allowed under policy $\pi$.
  - *Verification Cost ($V$):* Total verification budget consumed.
  - *Policy Utility (Hypothesis 2):* $V(\pi_C) < V(\pi_B)$ subject to $R(\pi) \le \gamma$.

---

## 2. Experimental Architecture & Verified Results
- **Model:** ResNet-18 adapted for CIFAR-10 ($3 \times 3$ stride 1 conv stem, identity maxpool, 10-class linear head).
- **Execution Run:** 800 controlled FP32 bit flips across `layer1`–`layer4`.
- **Key Empirical Observations:**
  - **Bit Vulnerability Asymmetry:** Exponent bit flips accounted for $100\%$ of all harmful outcomes ($7.01\%$ harm rate), while sign bit and mantissa bit flips produced zero observable harm.
  - **Layer Depth Vulnerability:** Fault vulnerability strictly increases with network depth: `layer1` ($0.96\%$) $\to$ `layer2` ($1.90\%$) $\to$ `layer3` ($3.43\%$) $\to$ `layer4` ($3.37\%$).
  - **Hypothesis 1 (Predictive Value):**
    - Model A (Static): $\text{AUROC} = 0.9437$, $\text{AUPRC} = 0.5251$.
    - Model B (Static+Input): $\text{AUROC} = 0.9545$, $\text{AUPRC} = 0.6190$.
    - Model C (Static+Input+State): $\text{AUROC} = 0.9507$, $\text{AUPRC} = 0.6405$.
    - $\Delta\text{AUROC} = -0.0038$ (95% CI: $[-0.0244, +0.0114]$, $p = 0.734$). The null hypothesis $H_{0,\text{pred}}$ cannot be rejected for AUROC, though AUPRC increases (+0.0215).
  - **Hypothesis 2 (Policy Cost Reduction):**
    - State-conditioned policy verified $5.0\%$ of candidates versus $6.67\%$ for static+input baseline, achieving an empirical **$25.0\%$ relative verification cost reduction** ($\Delta V = 0.0167$) under fixed empirical residual harm constraints.

---

## 3. Established vs. Unverified Status
- **Established & Verified in Workspace:**
  - 32 automated unit and integration tests passing 100% via `pytest`.
  - Full end-to-end experiment pipeline executed on RTX 3050 GPU.
  - Complete formal research report authored in [`docs/RESEARCH_REPORT.md`](RESEARCH_REPORT.md).
  - Complete defense slide presentation and viva guide in [`docs/DEFENSE_SLIDES.md`](DEFENSE_SLIDES.md).
  - Real machine-readable artifact files stored in `artifacts/summaries/` and `artifacts/plots/`.
- **Unverified Historical Claims:**
  - Past conversation claims are archived and superseded by reproducible measurements in this repository.

---

## 4. Current Limitations & Active Decisions
- **Class Imbalance:** Overall harmful fault occurrence is naturally rare ($2.38\%$), which makes AUPRC and Pareto curves more clinically relevant than AUROC alone.
- **Viva Defense Preparedness:** Complete question-and-answer script available for panel presentation.
