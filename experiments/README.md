# Experiment Execution & Tracking

This directory contains standalone execution scripts and run configurations for the project experiments.

## Directory Policy
- Every experiment run must reference a unique identifier (e.g., `EXP_001_FAULT_BASELINE`).
- Experiment configurations must be logged directly into `configs/` or saved as an immutable run config JSON alongside run outputs.
- Raw outputs must be stored in `artifacts/raw/<experiment_id>/` and machine-readable summaries in `artifacts/summaries/`.
- Every completed or attempted experiment must be registered in [docs/EXPERIMENT_REGISTRY.md](../docs/EXPERIMENT_REGISTRY.md).
