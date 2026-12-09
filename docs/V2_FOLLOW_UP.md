# Version 2 follow-up validation

The original upstream merge at `8f94496` passed 98 tests in a fresh checkout
using the retained CPU environment. Running two suites concurrently exposed
a test race over a shared output directory. The integration test now uses a
temporary directory allocated by pytest. The follow-up suite passed 102
tests with optional DeiT dependencies installed. Historical artifacts and
their original GPU provenance remain intact.
[Upstream test log](../evidence/follow-up/post-merge-tests.log) ·
[Follow-up test log](../evidence/follow-up/follow-up-tests.log)

## Independent CIFAR-10 protocol

The development set uses offsets 200–699 with fault seed 313. The final
set uses offsets 700–1049 and fault seed 419. Each input receives eight
draws per model, with the pinned ResNet-18 and fine-tuned MobileNetV3-small
checkpoints. The training, calibration, policy selection, and reserved
development partitions use disjoint input groups.

The development-only lock fixes the grouped split, source record digest,
model recipe, software versions, and two logistic policy thresholds. It
was written before the independent campaign ran. Both policies use a
development weighted residual-harm target of 10%. The independent
evaluation compares static and static-plus-state scoring against verify-all.
Replay cost reflects measured CPU replay time only. The bootstrap interval
resamples observed input groups and is conditional on the fitted policy.
[Policy lock](../evidence/follow-up/cifar10/policy-lock.json)

Development calibration contained 87 observed harms across 49 inputs.
Policy selection contained 75 harms across 50 inputs. Both policies had
finite thresholds. The development runner wrote its initial manifest after
the run, so its adapter and runner hashes reflect edits made after launch. The launch source
is recorded from the upstream worktree. Future run manifests capture those
hashes before profiling.
[Launch source](../evidence/follow-up/cifar10/development-launch-source.json)

The independent campaign recorded 369 harms across 5,600 injections on
350 inputs. The results below use 500 group-bootstrap resamples.

| Frozen policy | Observed harms missed | Weighted residual harm | 95% interval | Replay cost relative to verify-all |
| --- | ---: | ---: | ---: | ---: |
| Verify all | 0 | 0% | 0–0% | 100% |
| Static | 22 | 6.62% | 4.32–9.48% | 79.38% |
| Static plus clean state | 10 | 3.01% | 1.27–5.01% | 78.29% |

The pooled static result hides a model-specific miss rate. Static
scoring left 25.29% weighted residual harm on ResNet-18 and 0% on
MobileNet. The state-aware rates were 9.20% and 0.82%, respectively.
These are observed rates for an offline policy. The next study should
predeclare model-specific constraints and include the runtime cost of
acquiring and scoring the features.
[Independent evaluation](../evidence/follow-up/cifar10/locked-evaluation.json)

## Additional CPU evidence

| Pilot | Held-out clean accuracy | Injections | Harms | Trusted replay matches |
| --- | ---: | ---: | ---: | ---: |
| AG News, text LSTM | 57% | 800 | 12 | 800 |
| Free Spoken Digit Dataset, frequency-preserving CNN | 61% | 800 | 56 | 800 |
| UCR ECG5000, LSTM | 85% | 800 | 8 | 800 |
| Imagenette ten-class DeiT-Tiny | 96.7% | 240 | 1 | 240 |
| CIFAR-10 MobileNetV3-small, FP16 autocast | 62.5% | 160 | 19 | 160 |
| CIFAR-10 MobileNetV3-small, BF16 autocast | 62.5% | 160 | 24 | 160 |

AG News used a training-only vocabulary. The two FSDD campaigns used
different clips from the same held-out speaker, with training and
validation speakers excluded. ECG5000 used the fixed archive train/test
split and normalized using only the fitting subset. Each modality pilot
uses 100 held-out examples. ECG200 and the earlier FSDD baseline fell
below their clean-accuracy gates and were excluded from fault profiling.
[Modality evidence](../evidence/follow-up) ·
[AG News](https://huggingface.co/datasets/fancyzhx/ag_news) ·
[FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) ·
[UCR archive](https://www.timeseriesclassification.com/)

The full 1,000-class DeiT head obtained 63.3% on a 60-image Imagenette
slice and fell below its 70% gate. The ten-class pilot used another
60 images disjoint from that slice. Its classifier selects the ten
Imagenette classes from the pretrained output layer without fitting to
Imagenette examples. This is a restricted-label benchmark with one
observed harm. Pretraining overlap with Imagenette has not been audited.
[DeiT evidence](../evidence/follow-up/deit-tiny) ·
[Pretrained checkpoint](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) ·
[Imagenette](https://github.com/fastai/imagenette)

The FP16 and BF16 pilots perturbed native autocast activations. Risk
descriptors retain their FP32-based representation. The two precisions
use the same 40 CIFAR-10 inputs and seed. Bit widths and exponent fields
differ, so individual draws should be treated as separate precision
experiments. Raw INT8 hook tests remain available. Quantized graph
execution and CUDA measurements remain open.
[FP16 evidence](../evidence/follow-up/precision-float16) ·
[BF16 evidence](../evidence/follow-up/precision-bfloat16)

The exploratory MobileNetV3-small transfer from CIFAR-10 to CIFAR-100
kept the architecture fixed. Datasets, checkpoints, preprocessing, and
label spaces changed together. The weighted residual harm was 15.86%
for static-only scoring and 2.91% for static-plus-state scoring on
800 CIFAR-100 injections. Treat these results as exploratory because
this CIFAR-100 pilot was already used during earlier project reporting.
[Transfer output](../evidence/follow-up/cifar10-to-cifar100-transfer.json)

## Paired CIFAR-100 benchmark

The paired run reused the prior supervised MobileNet checkpoint and
added a ResNet-18 classifier fit on frozen ImageNet features. The two
ResNet candidates obtained 24.41% training-validation accuracy for
the linear probe and 13.67% after one complete fine-tuning epoch. The
linear probe was selected using only the 1,024-image validation split.

On 150 additional CIFAR-100 test inputs, clean accuracy was 24.67%
for ResNet-18 and 18.67% for MobileNet. The campaign recorded 38 and
65 harms respectively in 600 injections per model, with all 1,200
trusted replays matching the clean references. These are bounded
pilot classifiers.
[Paired campaign](../evidence/follow-up/cifar100/manifest.json) ·
[Training manifest](../evidence/follow-up/cifar100/resnet18-linear-training.json)

## Prospective CPU replay pilot

A fixed policy inspected the observed logits and requested replay for
nonfinite outputs or maximum softmax confidence below 0.50. The
measurement includes policy evaluation and any replay, with the initial
inference and injected fault harness outside the timing region. In 600
injections on 100 additional CIFAR-10 inputs, verify-all recovered all
74 observed harms. The confidence rule replayed 40.5% of candidates
and missed 31 harms, leaving 43.80% weighted residual harm. Median
decision-plus-replay latency was 0.137 ms for confidence and 7.091 ms
for verify-all. This fixed confidence rule fails the 10% harm target.
[Prospective pilot](../evidence/follow-up/prospective-confidence/summary.json)

## Score uncertainty and shift screening

Fifty input-group bootstrap refits estimated per-candidate score
instability on MobileNet, with separate resampling for training and
probability calibration. Median 90% interval width was 3.32 percentage
points in CIFAR-10 and 3.36 in CIFAR-100. A source-only feature-distance
screen flagged 1.90% and 2.28% of weighted rows, respectively. This
screen barely distinguished the dataset shift, so it remains an
exploratory diagnostic. The intervals estimate sensitivity to
resampling the fitted data.
[Uncertainty evidence](../evidence/follow-up/uncertainty/summary.json)

## Demo and viva

[Walkthrough and viva questions](V2_DEMO_AND_VIVA.md)

Build the React dashboard with `npm ci` and `npm run build` in
`frontend/`. Run `npm run dev` and select **Enter Dashboard**, then
**Version 2 Evidence**. Use the campaign selector to show how held-out
inputs, injected faults, observed harms and replay matches differ.
The legacy benchmark view remains available for the historical data.

- **Why split by input?** Multiple injections from one input share the
  clean representation, so splitting by injection would leak information.
- **What does verify-all establish?** It provides the replay-cost and
  residual-harm reference under the trusted replay assumption.
- **What does a measured replay match establish?** The software replay
  returned the same logits as the clean execution under this setup.
- **Why separate CPU and CUDA figures?** Device, batching, and execution
  kernels change runtime and can affect numerical outcomes.

## Research directions

1. **A matched-cost scheduling comparison.** Fix verification budgets
   ahead of time and compare random, static and state-aware policies
   on the same independently held-out input groups. Record missed
   harms and total latency, including feature extraction and scoring.
2. **Group-aware uncertainty under shift.** Report the number of
   distinct harmful inputs and calibrate by model or precision before
   allowing budget savings. Test the fallback on predeclared shifts
   with a separate unseen target set.
3. **A deployable signal.** Identify signals an inference runtime
   can actually observe before deciding on replay. Compare a cheap
   signal and trusted replay in a GPU experiment, then evaluate a
   hardware source of faults when equipment is available.
