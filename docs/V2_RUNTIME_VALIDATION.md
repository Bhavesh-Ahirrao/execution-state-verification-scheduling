# V2 runtime validation and project completion

## Recommended project title

**Execution-State-Aware Verification Scheduling for Neural Network Inference Under Activation Faults**

The title identifies the contribution, the inference setting, and the fault
model. The project compares static information, clean execution state, and
signals available during inference to select candidates for verification.
It uses controlled activation-bit injection and trusted replay. Hardware
fault tolerance and deployment guarantees remain open.

## Matched-budget CPU pilot

The policy compared four methods on the pinned ResNet-18 and MobileNetV3-small
CIFAR-10 checkpoints. A 40-image reference slice at offsets 1200–1239 provided the
median and median absolute deviation for each output logit. A different 80-image
slice at offsets 1240–1319 provided four exponent-enriched injections per image
per model. Both checkpoint and dataset digests are in the manifest. The
previous locked test and confidence pilot used earlier slices.

The policy allocated exactly eight replays per fixed 16-candidate window.
The methods used uniform random ranking, lower softmax confidence, or
maximum per-logit deviation from the reference median after scale
normalization. The two logit policies prioritized nonfinite outputs
within the cap. Verify-all supplied an unbudgeted reference. The
rankers used observed logits and fixed reference statistics. The
clean replay targets and harm outcomes were used for measurement.

| Model | Policy | Missed harms | Weighted residual harm | Mean measured pipeline ms per candidate |
| --- | --- | ---: | ---: | ---: |
| ResNet-18 | Verify all | 0 / 12 | 0% | 52.45 |
| ResNet-18 | Random | 6 / 12 | 50.00% | 39.18 |
| ResNet-18 | Confidence | 11 / 12 | 91.67% | 39.06 |
| ResNet-18 | Output deviation | 0 / 12 | 0% | 39.21 |
| MobileNetV3-small | Verify all | 0 / 27 | 0% | 12.31 |
| MobileNetV3-small | Random | 12 / 27 | 43.75% | 9.45 |
| MobileNetV3-small | Confidence | 11 / 27 | 42.71% | 9.71 |
| MobileNetV3-small | Output deviation | 4 / 27 | 10.42% | 9.44 |

The clean gates were 80% and 35%; observed clean accuracy was 96.25% and
55%, respectively. The 10% per-model harm target failed on MobileNet
for every budgeted policy. ResNet-18's zero observed misses came
from 11 harmful input groups. Its zero-width window-bootstrap interval
describes the sample and cannot establish a population safety bound.

The timing combines a shared instrumented faulted forward with amortized
ranking and measured replay handling. It excludes buffering and queue wait,
reference capture, input acquisition, and harm labeling. Actual hardware
latency and energy require separate measurement.

[Manifest and policy results](../evidence/runtime-matched/summary.json) ·
[ResNet-18 records](../evidence/runtime-matched/resnet18.csv) ·
[MobileNetV3-small records](../evidence/runtime-matched/mobilenet_v3_small.csv) ·
[108 passing CPU tests](../evidence/runtime-matched/tests.log)

## CUDA execution and acceptance

The CUDA runner requires the pinned test parquet, historical ResNet checkpoint
at `models/resnet18_cifar10.pth`, and a manifest with both checked checkpoints.
The output directory must be new. The runner executes the CPU regression suite,
both historical experiment pipelines at batch size 64, the matched-budget
benchmark on CUDA, and the FP16/BF16 CUDA campaigns.

```bash
scripts/run_v2_cuda_validation.sh configs/v2/checkpoints.local.json artifacts_v2/CUDA-VALIDATION
```

The preflight was exercised on this CPU host and stopped before creating an
output directory. GPU execution and the hardware setup remain unverified.
The CUDA pilot repeats the CPU slice for platform comparison. Use a new,
predeclared slice, larger independently sampled groups, and separate
development inputs for a confirmatory scheduling claim.

| Tracker | Remaining acceptance work |
| --- | --- |
| V2-01, V2-03 | Run the batch-64 CUDA reproduction against the historical setup. Report differences between platform, dependency version, or random coordinate draw separately. |
| V2-15, V2-22 | Validate shift detection and calibration on genuinely fresh targets across models and modalities. Predeclare fallback gates and measure false alarms and misses. |
| V2-24, V2-25, V2-26 | Move from software-induced faults and trusted reference replay to a deployment-relevant verifier. Measure queueing, inference, feature collection, scoring, and replay with model-specific harm limits and matched budgets. |
| V2-27, V2-29 | Run the CUDA tests and precision campaigns. Add and verify an actual quantized INT8 activation path with explicit quantization semantics. |
| V2-30 | Update the final paper after independent validation, keeping historical, offline, and prospective results distinguishable. |

The tracker retains 21 complete and 10 partial tasks. The runtime pilot and
CUDA preflight add evidence to the open tasks without closing them.
[Project tracker](V2_TRACKER.csv)
