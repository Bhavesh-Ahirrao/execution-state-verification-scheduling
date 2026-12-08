# Version 2 integration verification

The feature branch is based on `0dd60d980d9b836418bd2d7eba46e77697f9855b`.
Every file tracked by that commit, including the EXP_001–007 evidence under
`artifacts/`, has the same Git blob in the feature branch. The supplied V2
records and checkpoints remain under [evidence](../evidence). The runs here
are stored separately under [evidence/integration](../evidence/integration).

## Environment and tests

The integration used Python 3.12.14 and PyTorch 2.15.0+cpu. Dependency
versions are in the [package list](../evidence/integration/cpu-packages.txt).
NumPy 1.26.4 is required by the legacy dependency file. PyArrow 26.0.1 failed
to import with NumPy 1.x, so the integrated requirements use the verified
PyArrow 19 series. The legacy requirements and source were preserved.

| Suite | CPU result |
| --- | --- |
| Original | [32 passed](../evidence/integration/tests/legacy.log) |
| V2 | [66 passed](../evidence/integration/tests/v2.log) |
| Combined | [98 passed](../evidence/integration/tests/combined.log) |

The [ResNet adapter check](../evidence/integration/cifar10/resnet-parity.json)
used the pinned original checkpoint and CIFAR-10 test parquet. It obtained
exact matches on 8 clean logits, 32 stage activations, and 96 faulty logits.
The fault cases sampled all four original stages and one bit from each FP32
bit group. The checkpoint SHA-256 begins `f6562425` and the test parquet
SHA-256 begins `841389e6`. Full digests appear in the evidence.

## Legacy experiment reruns

The historical GPU runs used batch size 64. On the two-core CPU, the legacy
runners recompute the whole batch after each fault, so the completed CPU
reruns used batch size 1 with the same pinned inputs, seed 42, and full
injection counts. Batch size affects the random coordinate draws and CPU
execution can change fitted metrics. The resulting files are separate
from the historical baselines.

```bash
python -m experiments.run_experiment --num-samples 500 --injections-per-sample 4 --batch-size 1 --random-seed 42 --output-dir artifacts_v2/LEGACY-PRIMARY-CPU-B1
python -m scripts.run_rigorous_validation_suite --num-samples 1000 --injections-per-sample 4 --batch-size 1 --seed 42 --output-dir artifacts_v2/LEGACY-RIGOROUS-CPU-B1
```

The [primary CPU rerun](../evidence/integration/legacy-cpu/primary) matched
the archived 94.6% clean accuracy and the 39 harmful events in 2,000
injections. The state-over-static-plus-input AUROC delta was −0.0631 on
CPU and −0.0224 in the archived run.

The [rigorous CPU rerun](../evidence/integration/legacy-cpu/rigorous)
produced EXP_005–007 outputs and recorded 114 harms across 4,000 injections,
compared with 107 in the archive. The survey-weighted harm rates were 1.399%
on CPU and 1.311% in the archive. The original batch-64 GPU configuration
remains the reference for exact historical reproduction.

## Fresh V2 campaigns

- The [synthetic engineering smoke](../evidence/integration/synthetic)
  exercised all ten built-in adapters with 240 injections. It exercised the
  optional sensitivity probes and trusted replay.
- The [digits rerun](../evidence/integration/digits) matched the supplied
  pilot's 2,400 injections, 309 harms, and 2,400 replay matches over 200
  distinct held-out inputs. Both classifiers obtained 96.22% clean accuracy
  on the 450-example held-out set. The independent test campaign's logistic
  AUROC was 0.548 for static features and 0.529 with clean state features.
- The [Wine pilot](../evidence/integration/tabular) trained a three-class MLP
  using a training-only scaler. It classified 53 of 54 held-out inputs
  correctly. Across two disjoint 27-input campaigns it recorded 648
  injections, 68 harms, and 648 replay matches. All 18 independent risk
  comparisons fell back to verifying every candidate because the
  calibration partition had too few events.
- An exploratory [digits-to-Wine transfer](../evidence/integration/tabular/digits-to-wine.json)
  fit all estimators and thresholds on digits development data. On 324
  Wine injections, logistic AUROC was 0.455 for static features and 0.493
  with state features. The latter missed five of 32 harms, corresponding
  to a survey-weighted residual harm fraction of 13.86% against a 10%
  development target. Dataset, model, and modality shifted together.
- Two [CIFAR-10 ResNet campaigns](../evidence/integration/cifar10) used 100
  disjoint images each, fault seeds 101 and 202, and four injections per
  image. Clean accuracy was 95% and 91%. The campaigns recorded five and
  fifteen harms respectively. Independent evaluation used verify-all
  because the development calibration events were insufficient.
- [Paired CIFAR-10 campaigns](../evidence/integration/cifar10/cross-model-independent.json)
  used ResNet-18 and a supervised CIFAR-10 fine-tuned MobileNetV3-small.
  They reuse the same two 100-image ranges as the ResNet-only experiments
  and cover 1,600 injections with 113 harms and 1,600 replay matches.
  Clean accuracy was 95% then 91% for ResNet and 63% then 49% for MobileNet.
  The independent test recorded 63 harms over 800 injections. All 15
  comparisons used verify-all because development calibration had too few
  events. The [training manifest](../evidence/integration/cifar10/mobilenet-finetune-training.json)
  records 56.54% validation accuracy, the selected checkpoint hash, and the
  independent training-set validation partition.
- The [CIFAR-100 MobileNet pilot](../evidence/integration/cifar100/mobile)
  obtained 23.5% clean accuracy on 200 test images and recorded 87 harms
  and 800 trusted replay matches across 800 injections. The
  [training manifest](../evidence/integration/cifar100/mobilenet-finetune-training.json)
  records 20.62% accuracy on a separate 5,000-image training validation
  partition. The pilot used one architecture and its risk metrics are
  within-campaign estimates.

A replay match measures agreement to the clean reference when a trusted,
fault-free replay is assumed. The sensitivity probe is an offline
finite-difference measurement using two additional forwards per sampled
input/site. Prospective verification gains and safe deployment thresholds remain open. FP16, BF16, and raw INT8 logical XOR and
scoped hook tests cover CPU tensors. Campaign-level mixed precision,
affine quantization, and GPU behavior remain open.

## Roadmap dependencies

The [tracker](V2_TRACKER.csv) records the scope of each tested milestone.
Broader trained model and dataset benchmarks require validated checkpoints,
declared preprocessing, and independent inputs. Transfer, uncertainty, and
scheduler claims require enough independent events to estimate errors
without revisiting final test records. Prospective recovery and overhead
measurement then require an actual verifier, a locked scheduling policy,
and target hardware. The dashboard integration, final research report, and
demonstration depend on that evidence.
