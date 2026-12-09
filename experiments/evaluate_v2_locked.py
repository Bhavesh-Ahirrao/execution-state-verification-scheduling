"""Freeze offline CIFAR-10 risk policies before evaluating an independent campaign."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.v2.adapters import sha256
from src.v2.risk import RiskModel, calibrate_threshold, empirical, evaluate, grouped_split
from src.v2.validation import clustered_interval, independent_campaign_split


TIERS = ('static', 'pre_injection')
RECIPE_FILES = (
    Path(__file__),
    Path(__file__).resolve().parents[1] / 'src/v2/risk.py',
    Path(__file__).resolve().parents[1] / 'src/v2/features.py',
    Path(__file__).resolve().parents[1] / 'src/v2/validation.py',
)


def partition_counts(frame):
    harmful = frame.loc[frame.is_harmful == 1]
    return {
        'rows': len(frame), 'inputs': int(frame.group_id.nunique()),
        'harms': len(harmful), 'harmful_inputs': int(harmful.group_id.nunique()),
    }


def fit_policies(development, gamma):
    fit, calibration, validation, reserved = (
        development.iloc[indices] for indices in grouped_split(development.group_id, 42)
    )
    partitions = dict(zip(
        ('fit', 'calibration', 'validation', 'reserved'),
        map(partition_counts, (fit, calibration, validation, reserved)),
    ))
    policies = {}
    for tier in TIERS:
        model = RiskModel(tier, 'logistic').fit(fit, calibration)
        threshold = None
        if model.ready:
            value = calibrate_threshold(
                validation.is_harmful, model.predict(validation), gamma, validation.sampling_weight,
            )
            if np.isfinite(value):
                threshold = float(value)
        policies[tier] = (model, threshold)
    return partitions, policies


def make_lock(development_path, development, gamma, partitions, policies):
    return {
        'development_sha256': sha256(development_path),
        'development_campaign': str(development.campaign_id.iloc[0]),
        'gamma': gamma, 'split_seed': 42,
        'partitions': partitions,
        'policies': {
            tier: {'calibrated': model.ready, 'threshold': threshold}
            for tier, (model, threshold) in policies.items()
        },
        'recipe_sha256': {path.name: sha256(path) for path in RECIPE_FILES},
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__},
    }


def reliability_bins(outcome, score, weight):
    """Summarize fixed probability bands under the campaign sampling weights."""
    bins = np.minimum((score * 10).astype(int), 9)
    return [
        {
            'lower': index / 10, 'upper': (index + 1) / 10,
            'rows': int(mask.sum()), 'weighted_mass': float(weight[mask].sum() / weight.sum()),
            'mean_prediction': float(np.average(score[mask], weights=weight[mask])),
            'observed_harm': float(np.average(outcome[mask], weights=weight[mask])),
        }
        for index in range(10)
        if (mask := (bins == index)).any()
    ]


def evaluate_locked(test, policies):
    result = {}
    for name, (model, threshold) in {'verify_all': (None, None), **policies}.items():
        score = model.predict(test) if model is not None and model.ready else None
        verify = np.ones(len(test), dtype=bool) if threshold is None else score >= threshold
        outcomes = test.is_harmful.to_numpy(int)
        weights = test.sampling_weight.to_numpy(float)
        costs = test.replay_ms.to_numpy(float)
        result[name] = {
            'threshold': threshold,
            'overall': empirical(outcomes, verify, weights, costs),
            'residual_harm_interval': clustered_interval(
                test.group_id,
                lambda ix: empirical(outcomes[ix], verify[ix], weights[ix], costs[ix])['residual_harm'],
                n_boot=500,
            ),
            'by_model': {
                name: empirical(outcomes[ix], verify[ix], weights[ix], costs[ix])
                for name, ix in test.groupby('model_id').indices.items()
            },
        }
        if score is not None:
            result[name]['metrics'] = evaluate(outcomes, score, weights)
            result[name]['reliability_bins'] = reliability_bins(outcomes, score, weights)
    return result


def read_campaign(path):
    frame = pd.read_csv(path)
    if frame.empty or frame.campaign_id.nunique() != 1 or frame.synthetic.any():
        raise ValueError('Expected one nonempty real campaign')
    if set(frame.dataset_id) != {'cifar10:test'}:
        raise ValueError('Locked recipe expects CIFAR-10 test records')
    return frame


def write_json(path, content):
    with path.open('x') as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--gamma', default=.1, type=float)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if (args.test is None) != (args.output is None):
        parser.error('--test and --output must be supplied together')
    if not 0 < args.gamma < 1:
        parser.error('--gamma must lie strictly between zero and one')

    development = read_campaign(args.development)
    partitions, policies = fit_policies(development, args.gamma)
    lock = make_lock(args.development, development, args.gamma, partitions, policies)
    if args.test is None:
        write_json(args.lock, lock)
        return
    if json.loads(args.lock.read_text()) != lock:
        raise ValueError('Development inputs, recipe, versions or fitted thresholds differ from the lock')
    test = read_campaign(args.test)
    independent_campaign_split(
        pd.concat([development, test]), development.campaign_id.iloc[0], test.campaign_id.iloc[0],
    )
    checkpoint_columns = ['model_id', 'checkpoint_hash', 'bit_sampling']
    observed = set(map(tuple, test[checkpoint_columns].drop_duplicates().to_numpy()))
    expected = set(map(tuple, development[checkpoint_columns].drop_duplicates().to_numpy()))
    if expected != observed:
        raise ValueError('Test model, checkpoint or bit-sampling configuration differs')
    write_json(args.output, {
        'lock_sha256': sha256(args.lock), 'test_sha256': sha256(args.test),
        'campaign': str(test.campaign_id.iloc[0]), 'test_counts': partition_counts(test),
        'cost_basis': 'offline measured replay time; excludes scoring and feature overhead',
        'interpretation': 'Empirical risk and cluster intervals conditional on a frozen policy.',
        'policies': evaluate_locked(test, policies),
    })


if __name__ == '__main__':
    main()
