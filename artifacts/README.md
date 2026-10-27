# Artifacts Directory

This directory stores experiment evaluation summaries, statistical analysis outputs, and machine-readable data produced during execution.

## Structure
- `artifacts/raw/`: Raw fault injection logs, per-sample predictions, and detailed tensors (ignored by git if large).
- `artifacts/summaries/`: Serialized summary metrics (JSON, CSV) verifying policy performance, calibration curves, and ROC/PR tables.
- `artifacts/plots/`: Generated publication-quality empirical plots (CDF of logit disturbance, ROC curves, Pareto curves of verification cost vs. residual harm).

## Ground Rules
- No numerical findings from historical unverified notes are stored here as raw measurements.
- Only measurements produced directly by reproducing code in this repository belong here.
