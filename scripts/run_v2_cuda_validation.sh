#!/usr/bin/env bash
# Run from the repository root with a CUDA-enabled PyTorch environment.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    printf 'Usage: %s CHECKPOINT_MANIFEST NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python - "$1" <<'PY'
import json
from pathlib import Path
import sys
import torch
from src.v2.adapters import sha256

if not torch.cuda.is_available():
    raise SystemExit('CUDA is required; no experiment was started')
legacy = Path('models/resnet18_cifar10.pth')
expected = 'f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a'
dataset = Path('data/cifar10_test.parquet')
if sha256(legacy) != expected:
    raise SystemExit('Legacy ResNet checkpoint does not match the pinned digest')
if sha256(dataset) != '841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de':
    raise SystemExit('CIFAR-10 parquet does not match the pinned digest')
manifest = json.loads(Path(sys.argv[1]).read_text())
for name in ('resnet18', 'mobilenet_v3_small'):
    entry = manifest[name]
    if sha256(entry['path']) != entry['sha256'].lower():
        raise SystemExit(f'Checkpoint digest mismatch for {name}')
if manifest['resnet18']['sha256'].lower() != expected:
    raise SystemExit('V2 manifest must use the pinned legacy ResNet checkpoint')
PY
results="$2"
mkdir -- "$results"
git rev-parse HEAD > "$results/commit.txt"
nvidia-smi > "$results/nvidia-smi.txt"
python -m pip freeze > "$results/dependencies.txt"
python -m pytest -q | tee "$results/tests.log"
python -m experiments.run_experiment --num-samples 500 --injections-per-sample 4 --batch-size 64 --random-seed 42 --output-dir "$results/legacy-primary" | tee "$results/legacy-primary.log"
python -m scripts.run_rigorous_validation_suite --num-samples 1000 --injections-per-sample 4 --batch-size 64 --seed 42 --output-dir "$results/legacy-rigorous" | tee "$results/legacy-rigorous.log"
python -m experiments.benchmark_v2_matched_budget --checkpoint "$1" --device cuda --output "$results/runtime-matched"
for precision in float16 bfloat16; do
    python -m experiments.run_v2 --models mobilenet_v3_small --checkpoints "$1" --samples 40 --sample-offset 1320 --injections 4 --campaign-id "CIFAR10-CUDA-${precision}" --output "$results/${precision}" --seed 523 --device cuda --activation-dtype "$precision" --min-clean-accuracy .35 --recovery
done
