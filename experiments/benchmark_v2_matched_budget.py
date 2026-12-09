"""Compare windowed runtime replay policies at a matched replay-count budget."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from src.v2.adapters import build, sha256
from src.v2.campaign import timed
from src.v2.datasets import CIFAR_PREPROCESS, samples
from src.v2.faults import sample_fault
from src.v2.instrumentation import run
from src.v2.metrics import harm
from src.v2.recovery import verify_and_recover
from src.v2.risk import empirical
from src.v2.validation import clustered_interval


POLICIES = ('random', 'confidence', 'output_deviation', 'verify_all')


def select_replays(logits, policy, budget, rng, center, scale):
    """Only observed logits and development statistics enter ranked decisions."""
    if policy == 'verify_all':
        return np.ones(len(logits), dtype=bool)
    if policy == 'random':
        scores = rng.random(len(logits))
    else:
        observed = torch.cat(logits).double()
        finite = torch.isfinite(observed).all(dim=1)
        if policy == 'confidence':
            ranking = -observed.softmax(dim=1).amax(dim=1)
        elif policy == 'output_deviation':
            ranking = ((observed - center) / scale).abs().amax(dim=1)
        else:
            raise ValueError(f'Unknown policy {policy}')
        scores = ranking.masked_fill(~finite, torch.inf).cpu().numpy()
    selected = np.zeros(len(logits), dtype=bool)
    selected[np.argsort(-scores, kind='stable')[:budget]] = True
    return selected


def input_digest(x):
    return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()


def reference_statistics(reference):
    # CUDA median(dim=...) returns indices and is rejected in deterministic mode.
    cpu_reference = reference.to(device='cpu', dtype=torch.float64)
    center = cpu_reference.median(dim=0).values
    scale = (cpu_reference - center).abs().median(dim=0).values.clamp_min(.1)
    return center.to(reference.device), scale.to(reference.device)


def run_model(args, name, checkpoint):
    if checkpoint['preprocessing'] != CIFAR_PREPROCESS:
        raise ValueError(f'Unexpected preprocessing for {name}')
    adapter = build(name, checkpoint=checkpoint['path'], expected_hash=checkpoint['sha256'],
                    device=args.device)
    development = list(samples(adapter, args.reference_inputs, args.data_dir, 42, False,
                               offset=args.reference_offset))
    heldout = list(samples(adapter, args.inputs, args.data_dir, 42, False, offset=args.offset))
    if {input_digest(x) for _, x, _ in development} & {input_digest(x) for _, x, _ in heldout}:
        raise ValueError('Reference inputs and test inputs share image content')
    with torch.inference_mode():
        reference = torch.cat([adapter.model(x.to(args.device)) for _, x, _ in development])
        center, scale = reference_statistics(reference)
        correct = sum(int(adapter.model(x.to(args.device)).argmax()) == y for _, x, y in heldout)
    accuracy = correct / len(heldout)
    if accuracy < args.min_clean_accuracy[name]:
        raise ValueError(f'{name} clean accuracy {accuracy:.3f} below predeclared gate')
    coordinates = random.Random(args.seed)
    order = random.Random(args.seed + 1)
    ranking = np.random.default_rng(args.seed + 2)
    rows = []
    for start in range(0, len(heldout), args.window):
        candidates = []
        for sample_id, x, _ in heldout[start:start + args.window]:
            x = x.to(args.device)
            clean, sites = run(adapter.model, (x,), modules=adapter.sites, capture=True)
            for draw in range(args.draws):
                site = coordinates.choice(tuple(sites))
                fault, weight = sample_fault(site, sites[site], coordinates, 'exponent_enriched')
                (observed, _), forward_ms = timed(
                    lambda: run(adapter.model, (x,), modules=adapter.sites, fault=fault), args.device,
                )
                candidates.append((x, clean, observed, {
                    'sample_id': sample_id, 'window_id': start, 'draw': draw,
                    'site': site.module, 'element': fault.element, 'bit': fault.bit,
                    'weight': weight, 'harm': harm(clean, observed)['is_harmful'],
                    'instrumented_forward_ms': forward_ms,
                }))
        budget = len(candidates) * args.budget_percent // 100
        observed_logits = [observed for _, _, observed, _ in candidates]
        policies = list(POLICIES)
        order.shuffle(policies)
        for policy in policies:
            selected, decision_ms = timed(
                lambda: select_replays(observed_logits, policy, budget, ranking, center, scale),
                args.device,
            )
            for (x, clean, observed, row), verify in zip(candidates, selected):
                (output, replayed), replay_ms = timed(
                    lambda: verify_and_recover(adapter, x, observed, bool(verify)), args.device,
                )
                row[f'{policy}_replayed'] = replayed
                row[f'{policy}_output_harm'] = harm(clean, output)['is_harmful']
                row[f'{policy}_handling_ms'] = replay_ms
                row[f'{policy}_decision_share_ms'] = decision_ms / len(candidates)
        rows.extend(row for _, _, _, row in candidates)
    return pd.DataFrame(rows), accuracy, adapter.checkpoint_hash


def summarize(frame, harm_limit):
    result = {}
    harmed = frame.harm.to_numpy(int)
    weights = frame.weight.to_numpy(float)
    for policy in POLICIES:
        selected = frame[f'{policy}_replayed'].to_numpy(bool)
        remaining = frame[f'{policy}_output_harm'].to_numpy(int)
        if not np.array_equal(remaining, harmed * ~selected):
            raise RuntimeError('Replay outcomes disagree with the trusted-reference assumption')
        metrics = empirical(harmed, selected, weights)
        del metrics['weighted_cost_fraction']
        interval = clustered_interval(
            frame.window_id,
            lambda ix: empirical(harmed[ix], selected[ix], weights[ix])['residual_harm'],
            n_boot=500,
        )
        decision = frame[f'{policy}_decision_share_ms']
        handling = frame[f'{policy}_handling_ms']
        metrics.update({
            'residual_harm_interval_by_window': interval,
            'point_estimate_meets_harm_limit': None if metrics['residual_harm'] is None
                else metrics['residual_harm'] <= harm_limit,
            'decision_mean_ms_per_candidate': float(decision.mean()),
            'handling_mean_ms_per_candidate': float(handling.mean()),
            'instrumented_total_mean_ms_per_candidate': float(
                (frame.instrumented_forward_ms + decision + handling).mean()),
        })
        result[policy] = metrics
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--reference-offset', type=int, default=1200)
    p.add_argument('--reference-inputs', type=int, default=40)
    p.add_argument('--offset', type=int, default=1240)
    p.add_argument('--inputs', type=int, default=80)
    p.add_argument('--draws', type=int, default=4)
    p.add_argument('--window', type=int, default=4, help='Inputs per decision window')
    p.add_argument('--budget-percent', type=int, default=50)
    p.add_argument('--seed', type=int, default=941)
    p.add_argument('--harm-limit', type=float, default=.10)
    p.add_argument('--resnet-clean-gate', type=float, default=.80)
    p.add_argument('--mobile-clean-gate', type=float, default=.35)
    args = p.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    if min(args.inputs, args.reference_inputs, args.draws, args.window) < 1:
        p.error('Input, draw and window counts must be positive')
    if args.inputs % args.window or args.window * args.draws * args.budget_percent % 100:
        p.error('Use full windows and an integral replay count per window')
    if not 0 < args.budget_percent < 100 or not 0 < args.harm_limit < 1:
        p.error('Expected a replay budget inside (0, 100) and a harm limit inside (0, 1)')
    if min(args.offset, args.reference_offset) < 0 or (
        max(args.offset, args.reference_offset)
        < min(args.offset + args.inputs, args.reference_offset + args.reference_inputs)
    ):
        p.error('Reference and test input ranges must be nonnegative and disjoint')
    args.min_clean_accuracy = {'resnet18': args.resnet_clean_gate,
                               'mobilenet_v3_small': args.mobile_clean_gate}
    if not all(0 < gate <= 1 for gate in args.min_clean_accuracy.values()):
        p.error('Clean-accuracy gates must lie in (0, 1]')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = json.loads(args.checkpoint.read_text())
    report = {
        'arguments': {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        'torch': torch.__version__, 'device': torch.cuda.get_device_name() if args.device == 'cuda' else 'CPU',
        'source_sha256': {str(path): sha256(path) for path in
                          sorted([Path(__file__), *Path('src/v2').glob('*.py')])},
        'dataset_sha256': sha256(args.data_dir / 'cifar10_test.parquet'),
        'timing_scope': 'Instrumented faulted forward plus amortized ranking and handling. '
                        'Excludes window queueing, reference capture and harness labels. Forward timing is shared.',
        'models': {},
    }
    for name in args.min_clean_accuracy:
        frame, accuracy, digest = run_model(args, name, checkpoints[name])
        path = args.output / f'{name}.csv'
        frame.to_csv(path, index=False)
        report['models'][name] = {
            'clean_accuracy': accuracy, 'checkpoint_sha256': digest, 'records_sha256': sha256(path),
            'inputs': int(frame.sample_id.nunique()), 'harms': int(frame.harm.sum()),
            'harmful_inputs': int(frame.loc[frame.harm == 1, 'sample_id'].nunique()),
            'policies': summarize(frame, args.harm_limit),
        }
    with (args.output / 'summary.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
