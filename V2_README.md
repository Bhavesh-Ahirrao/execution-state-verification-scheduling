# Universal verification framework — V2 development increment

V2 is an additive research implementation based on `master` at
`0dd60d980d9b836418bd2d7eba46e77697f9855b`. The existing EXP_001–007
evidence remains under `artifacts/`. The supplied archive's V2 evidence is
under `evidence/`; see the [integration verification](docs/V2_INTEGRATION.md)
for initial runs, the [follow-up report](docs/V2_FOLLOW_UP.md)
for scaled and cross-modality results, and the [tracker](docs/V2_TRACKER.csv) for milestone status.


For an NVIDIA laptop, follow the [GPU handoff](docs/V2_GPU_HANDOFF.md) for pinned inputs, a smoke test, and the resumable full run.

## Install and verify

Use a matching PyTorch and torchvision build for the target device. Install
`requirements-v2.txt` to include the legacy dependencies and a Parquet reader
compatible with the legacy NumPy pin. Run from the repository root:

```bash
python -m pip install -r requirements-v2.txt
python -m pytest -q --ignore=tests/test_v2_core.py
python -m pytest -q tests/test_v2_core.py
python -m pytest -q
python -m experiments.run_v2 --models resnet18 mobilenet_v3_small vit_tiny mlp lstm --synthetic --samples 12 --injections 2 --campaign-id V2-LOCAL-SMOKE --output artifacts_v2/LOCAL-SMOKE --recovery --sensitivity
```

Use a new output directory for each campaign.

## What was actually built

- `src/v2/adapters.py`: the original ten model adapters, a spectral audio adapter, optional canonical DeiT-Tiny support, a trusted factory registry, strict checkpoint SHA-256 validation; explicit synthetic mode only for random initialization. `vit_tiny` is a small custom patch transformer, not an externally pretrained canonical ViT-Tiny.
- `src/v2/faults.py`: arbitrary-rank batch-first dense FP32 logical bit flips; clone before mutation, bit-exact XOR and sampling weights. Rank one represents a batch of scalars. Noncontiguous tensors are copied in logical order. No claims about physical addresses, aliasing outside the observed output, or actual DRAM fault rates.
  The Python API also accepts explicit `dtype=torch.float16`, `torch.bfloat16`, or `torch.int8` for logical XOR and scoped hooks. Raw INT8 supports uniform bit sampling. The campaign CLI defaults to FP32 and supports FP16 or BF16 autocast with `--activation-dtype`. INT8 remains available in the tensor API.
- `src/v2/instrumentation.py`: scoped removable forward hooks, repeated invocation identifiers and plain list/tuple/dict tensor paths. Full-forward execution is the reference; adapters must choose batch-first, non-aliased observation points. Compiled, concurrent, arbitrary dynamic graph, custom output containers and persistent faults are not certified.
- `src/v2/datasets.py`: synthetic, local CIFAR-10 parquet or torchvision test set, preprocessed local NPZ arrays with stable identity. Original CIFAR normalization is preserved from the pinned rigorous runner: mean (.4914,.4822,.4465), std (.2023,.1994,.2010).
- `src/v2/features.py`, `metrics.py`, `risk.py`: architecture-relative descriptors, numerical exponent summaries, classification harm, grouped four-way split, three risk estimators, calibration, empirical risk/cost scheduling, conservative fallback. Features called `pre_injection` are clean simulated observations, **not automatically available before a real fault**. Clean final logits are oracle-only. No production guarantee.
- `src/v2/sensitivity.py`: optional offline directional probes of downstream logit and clean top-two margin sensitivity. Each sampled site uses two trusted forwards per input and records their cost. The `offline_sensitivity` feature tier requires probe columns.
- `src/v2/validation.py`: grouped bootstrap, held-out architecture split, independent campaign split; `src/v2/recovery.py`: reference output replay under assumed transient fault and trusted input/weights/replay.
- `experiments/run_v2.py`: configurable record generation, provenance, timing, standalone statistical summaries. `train_v2_classifier.py`: optional CIFAR training with held-out training-set validation. `benchmark_v2_digits.py`: reproducible real-data CPU pilot. `evaluate_v2_transfer.py`, `evaluate_v2_independent.py`: research evaluation. `render_v2_report.py`: artifact-driven standalone HTML, not integrated into legacy React dashboard.

## Reproduce the completed CPU pilot

```bash
python -m experiments.benchmark_v2_digits --output artifacts_v2/DIGITS-PILOT --samples 100 --injections 6 --epochs 20
python -m experiments.evaluate_v2_independent --records artifacts_v2/DIGITS-PILOT/records.csv --train-campaign DIGITS-PILOT-A --test-campaign DIGITS-PILOT-B --output artifacts_v2/DIGITS-PILOT/independent_evaluation.json
python -m experiments.render_v2_report --pilot artifacts_v2/DIGITS-PILOT/summary.json --external artifacts_v2/DIGITS-PILOT/independent_evaluation.json --output artifacts_v2/DIGITS-PILOT/report.html
```

Evidence included under `evidence/`: 56 passing new tests; 10 built-in models / 240 synthetic injections; real sklearn digits pilot (2 trained architectures, 2,400 injections, 309 observed harmful events, 2,400 trusted replay outputs equal to clean references), independent campaign evaluation and raw records, hashes, splits, pilot checkpoints and static dashboard. The two independent campaigns each contain 100 disjoint held-out inputs and 1,200 injections across both models; there are 200 distinct campaign inputs total, not 2,400 distinct inputs. Synthetic results are not accuracy or reliability estimates for deployed models. The pilot's independent results do not support the claim that state features improve risk prediction. No claim of superior scheduling, physical mitigation or arbitrary architecture support is made.

## CIFAR campaigns

The [legacy reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) records the
original CIFAR-10 checkpoint and test parquet hashes. Put the checkpoint at
`models/resnet18_cifar10.pth` and the parquet at `data/cifar10_test.parquet`.
The example manifest pins the checkpoint hash and preprocessing. Verify the
parquet checksum before comparing with EXP_001–007. To check implementation
parity, run:

```bash
python -m experiments.check_v2_resnet_parity
```

To build a compatible MobileNet checkpoint, use the official training split,
either `data/cifar-10-batches-py/` or a trusted local `--train-parquet`. The
trainer holds back a portion of the training split for checkpoint selection:

```bash
python -m experiments.train_v2_classifier --model mobilenet_v3_small --data-dir data --output artifacts_v2/MOBILE-TRAIN --epochs 30 --device cuda
```

Copy the example checkpoint manifest to a local path and fill in the MobileNet
entry using the training manifest. Choose a clean-accuracy gate justified by
the model and dataset, then start with a bounded pilot. For example:

```bash
python -m experiments.run_v2 --models resnet18 mobilenet_v3_small --checkpoints configs/v2/checkpoints.local.json --samples 100 --injections 4 --campaign-id CIFAR10-CROSS-MODEL-PILOT --output artifacts_v2/CIFAR10-CROSS-MODEL-PILOT --device cuda --recovery --min-clean-accuracy .70
```

For an independent campaign, choose a disjoint `--sample-offset` and a new
fault `--seed`. Keep the final test records held out during development.
The independent evaluator rejects shared group IDs and identical input
content across campaigns. `--input-seed` sets synthetic input identity and
initialization, while `--seed` controls fault coordinates.

For CIFAR-100, pass `--dataset cifar100` to the trainer and runner. Use the
torchvision local layout or pass the official training parquet to the trainer
and put the test parquet at `data/cifar100_test.parquet` with `img` and
`fine_label` columns. The trainer writes the CIFAR-100 preprocessing ID into
its checkpoint manifest. The runner checks that ID and selects a 100-class head.

## Additional modalities

The input contract for text LSTM is fixed-length integer token IDs in [0,128), length 12; audio is FP32 [1,128]; LSTM/GRU and tiny sequence transformer are [12,16]; tabular MLP is 16 features. These are engineering prototypes, not trained domain models. The CLI can accept preprocessed `.npz` containing `x`, `y`, optional `ids` (no pickle), via `--npz`, `--dataset-id`, `--preprocessing`, and `--classes`. A trusted trained checkpoint and matching declared preprocessing are mandatory for non-synthetic runs. A custom model may be registered through the Python API; the CLI currently exposes built-in registry names only. No claim of direct PDF/audio-file/text tokenization support is made.

## Tabular pilot

The Wine pilot trains an MLP with preprocessing fit on the training partition.
It profiles two disjoint subsets of the held-out inputs:

```bash
python -m experiments.benchmark_v2_wine --output artifacts_v2/WINE-PILOT
python -m experiments.evaluate_v2_independent --records artifacts_v2/WINE-PILOT/records.csv --train-campaign WINE-PILOT-A --test-campaign WINE-PILOT-B --output artifacts_v2/WINE-PILOT/independent_evaluation.json
```

For an exploratory cross-dataset evaluation, combine records from a source
campaign and a distinct real target campaign in one CSV. Pass both IDs and
`--dataset-transfer` to the independent evaluator. Training, calibration, and
threshold selection use only source data. Treat a change of model or modality
as a possible confound.

## Follow-up experiments

Use `experiments.benchmark_v2_modalities` with a local AG News parquet
pair, the FSDD recordings directory, or an extracted UCR ECG archive.
The command help lists the dataset names and flags. The trainer records
training-only preprocessing, the held-out clean gate, and campaign
results.

Install `requirements-vit.txt` for the optional DeiT-Tiny model. Use
`experiments.prepare_v2_imagenette` to build the pinned validation
slice and an optional ten-class projection of its pretrained head.
For prospective CPU replay timing, use
`experiments.benchmark_v2_prospective`.

The [demo and viva guide](docs/V2_DEMO_AND_VIVA.md) covers the React
evidence view and interpretation of the validated results.

## Remaining roadmap

Use [the project tracker](docs/V2_TRACKER.csv) for the 31 tracked tasks and
[the integration verification](docs/V2_INTEGRATION.md) for evidence and
dependencies. The research roadmap requires trained model and dataset
validation, prospective scheduling and verification, hardware and precision
coverage, and final reporting.
