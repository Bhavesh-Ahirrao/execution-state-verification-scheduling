"""Compare observed-logit replay decisions against verify-all under simulated faults."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from src.v2.adapters import build, sha256
from src.v2.datasets import CIFAR_PREPROCESS, samples
from src.v2.faults import sample_fault
from src.v2.instrumentation import run
from src.v2.metrics import harm
from src.v2.recovery import verify_and_recover
from src.v2.risk import empirical


def confidence_policy(observed):
    if not torch.isfinite(observed).all():
        return True
    confidence = observed.softmax(dim=-1).max()
    return bool(confidence < .50)


def measure_replay(adapter, x, observed, always_verify):
    start = time.perf_counter_ns()
    selected = always_verify or confidence_policy(observed)
    output, replayed = verify_and_recover(adapter, x, observed, selected)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return output, replayed, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model_id = 'mobilenet_v3_small'
    config = json.loads(args.checkpoint.read_text())[model_id]
    if config['preprocessing'] != CIFAR_PREPROCESS:
        raise ValueError('Expected CIFAR-10 checkpoint preprocessing')
    adapter = build(model_id, checkpoint=config['path'], expected_hash=config['sha256'])
    rng = random.Random(839)
    rows = []
    correct = 0
    for sample_id, x, label in samples(adapter, 100, args.data_dir, 42, False, offset=1100):
        clean, activations = run(adapter.model, (x,), modules=adapter.sites, capture=True)
        correct += int(clean.argmax()) == label
        sites = tuple(activations)
        for draw in range(6):
            site = rng.choice(sites)
            fault, weight = sample_fault(site, activations[site], rng, 'exponent_enriched')
            observed, _ = run(adapter.model, (x,), modules=adapter.sites, fault=fault)
            row = {
                'sample_id': sample_id, 'draw': draw, 'module': site.module,
                'element': fault.element, 'bit': fault.bit,
                'weight': weight, 'injected_harm': harm(clean, observed)['is_harmful'],
            }
            # Alternate measurement order to reduce systematic cache effects.
            order = [('confidence', False), ('verify_all', True)]
            if draw % 2:
                order.reverse()
            for policy, always_verify in order:
                output, replayed, elapsed = measure_replay(adapter, x, observed, always_verify)
                row[f'{policy}_replayed'] = replayed
                row[f'{policy}_elapsed_ms'] = elapsed
                row[f'{policy}_output_harm'] = harm(clean, output)['is_harmful']
            rows.append(row)

    if correct < 35:
        raise ValueError('Clean accuracy fell below the predeclared 35% pilot gate')
    args.output.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(rows)
    records = args.output / 'records.csv'
    frame.to_csv(records, index=False)
    result = {
        'torch': torch.__version__, 'checkpoint_sha256': adapter.checkpoint_hash,
        'source_sha256': sha256(Path(__file__)),
        'dataset_sha256': sha256(args.data_dir / 'cifar10_test.parquet'),
        'records_sha256': sha256(records), 'seed': 839, 'sample_offset': 1100,
        'inputs': 100, 'clean_accuracy': correct / 100, 'rows': len(frame),
        'harm_events': int(frame.injected_harm.sum()),
        'assumptions': 'CPU software injection, trusted replay, observed logits available to the policy',
        'timing': 'Decision and any replay; first inference and harness fault injection excluded',
        'policies': {},
    }
    for policy in ('verify_all', 'confidence'):
        elapsed = frame[f'{policy}_elapsed_ms'].to_numpy()
        metrics = empirical(frame.injected_harm, frame[f'{policy}_replayed'], frame.weight)
        result['policies'][policy] = {
            **metrics, 'median_ms': float(np.median(elapsed)),
            'p95_ms': float(np.quantile(elapsed, .95)),
            'output_harms': int(frame[f'{policy}_output_harm'].sum()),
        }
    summary = json.dumps(result, indent=2, allow_nan=False)
    (args.output / 'summary.json').write_text(summary + '\n')
    print(summary)


if __name__ == '__main__':
    main()
