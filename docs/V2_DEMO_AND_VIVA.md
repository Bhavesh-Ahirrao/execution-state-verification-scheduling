# Version 2 demo and viva

## Demo walkthrough

1. From the repository root, install `requirements-vit.txt` and run
   `python -m pytest -q`. The reference follow-up environment passed
   102 CPU tests. The extra requirements enable the canonical DeiT
   adapter.
2. In `frontend/`, run `npm ci`, then `npm run build`. Serve the build
   with `npm run preview`. Open the preview URL, select **Enter
   Dashboard**, and choose **Version 2 Evidence**.
3. Select **Independent CIFAR-10**. Describe the 350 independent inputs,
   369 harms, and policies fixed on the development campaign. Compare
   verify-all with static and static-plus-state scoring.
4. Open one non-image campaign and explain the dataset, held-out split,
   clean accuracy gate, and trusted replay assumption. The existing
   **Empirical Benchmarks** page shows the historical legacy data.
5. Close with the confidence-policy result and the subgroup finding.
   The prospective CPU confidence rule missed 31 of 74 harms. The pooled
   static policy met the 10% target on the independent offline study but
   left 25.29% weighted residual harm on ResNet-18.

[Reference evidence and interpretation](V2_FOLLOW_UP.md)

## Questions and answers

### What does a logical activation fault represent?

The harness flips a selected bit in an observed activation and continues
the forward pass. It models one software-injected transient event.
Hardware fault measurement would require a separate validation setup.

### How was data leakage controlled?

Each input belongs to one group regardless of injections or models.
Training, probability calibration, policy selection, and independent
test use separate input groups. The external evaluation also checks
input digests across campaigns.

### Why report weighted residual harm?

The campaign deliberately oversamples bit groups. Sampling weights map
the observed harm and miss counts back to the declared logical bit
distribution. They do not estimate a physical device's upset rate.

### What changed after the smaller pilot?

The scaled development calibration split contained 87 observed harms
across 49 inputs. Both logistic policies calibrated and had finite
thresholds before the independent campaign ran.

### How much replay cost did the state-aware policy save?

Its weighted replay cost was 78.29% of verify-all on the independent
CPU benchmark. That is a 21.71% reduction in the measured replay
component. Feature acquisition, scoring, and overall latency require
separate measurement.

### Can the 3.01% residual harm be treated as a guarantee?

It describes the held-out sample under the campaign's declared fault
distribution. The bootstrap interval accounts for clustered inputs in
that evaluation. Deployment guarantees need uncertainty, shift, and
hardware validation.

### Why did the observed-confidence policy fail?

An output can remain confidently wrong after an injected fault. The
fixed confidence rule left 43.80% weighted residual harm in its CPU
trial, so confidence alone is an insufficient verification signal here.

### What's the next experiment?

Compare deployable signal policies at matched verification budgets
and predeclare separate harm constraints for each model and precision.
Record inference, scoring, and replay end to end on target hardware.
