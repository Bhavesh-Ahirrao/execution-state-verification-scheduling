"""Estimate score instability and screen feature shift on independent campaigns."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from src.v2.adapters import sha256
from src.v2.risk import RiskModel, grouped_split
from src.v2.validation import independent_campaign_split


def sample_groups(frame, rng):
    """Resample complete input clusters while preserving each cluster's rows."""
    groups = list(frame.groupby('group_id', sort=True).indices.values())
    draws = rng.integers(len(groups), size=len(groups))
    return frame.iloc[np.concatenate([groups[index] for index in draws])]


def read_campaign(path):
    frame = pd.read_csv(path)
    frame = frame.loc[frame.model_id == 'mobilenet_v3_small'].reset_index(drop=True)
    if frame.empty or frame.synthetic.any() or frame.campaign_id.nunique() != 1:
        raise ValueError('Expected one real MobileNetV3-small campaign')
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--independent', required=True, type=Path)
    parser.add_argument('--shifted', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--draws', type=int, default=50)
    args = parser.parse_args()
    if args.draws < 10:
        parser.error('At least ten bootstrap draws required')
    source, test, shifted = map(read_campaign, (args.development, args.independent, args.shifted))
    if (set(source.dataset_id) != set(test.dataset_id)
            or set(source.dataset_id) & set(shifted.dataset_id)):
        raise ValueError('Expected one same-dataset campaign and one different-dataset campaign')
    for target in (test, shifted):
        independent_campaign_split(
            pd.concat([source, target]), source.campaign_id.iloc[0], target.campaign_id.iloc[0],
        )
    train, calibration, validation, _ = (
        source.iloc[indices] for indices in grouped_split(source.group_id, 42)
    )
    baseline = RiskModel('pre_injection', 'logistic').fit(train, calibration)
    if not baseline.ready:
        raise ValueError('Insufficient source calibration events')
    scaler = StandardScaler().fit(baseline.matrix(train))
    covariance = LedoitWolf().fit(scaler.transform(baseline.matrix(train)))

    def distance(frame):
        return covariance.mahalanobis(scaler.transform(baseline.matrix(frame)))

    cutoff = float(np.quantile(distance(validation), .95))
    rng = np.random.default_rng(719)
    draws = []
    for _ in range(args.draws):
        model = RiskModel('pre_injection', 'logistic').fit(
            sample_groups(train, rng), sample_groups(calibration, rng),
        )
        if model.ready:
            draws.append(np.concatenate([model.predict(test), model.predict(shifted)]))
    if len(draws) < .8 * args.draws:
        raise ValueError('Too few bootstrap draws met the calibration requirement')

    combined = pd.concat([test, shifted], ignore_index=True)
    lower, upper = np.quantile(draws, [.05, .95], axis=0)
    distances = np.concatenate([distance(test), distance(shifted)])
    records = combined[['campaign_id', 'group_id', 'draw_id', 'sampling_weight']].copy()
    records['probability_lower'] = lower
    records['probability_upper'] = upper
    records['probability_width'] = upper - lower
    records['distance'] = distances
    records['shift_flag'] = distances > cutoff
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'predictions.csv'
    records.to_csv(path, index=False)
    report = {
        'source_sha256': sha256(Path(__file__)),
        'input_sha256': {
            name: sha256(getattr(args, name)) for name in ('development', 'independent', 'shifted')
        },
        'predictions_sha256': sha256(path), 'bootstrap_draws': len(draws),
        'requested_draws': args.draws, 'distance_cutoff': cutoff,
        'method': '90% central resampling interval with separate training and calibration input bootstraps',
        'scope': 'Exploratory score stability, not predictive coverage or a safety guarantee.',
        'campaigns': {
            name: {
                'rows': len(group), 'groups': int(group.group_id.nunique()),
                'median_probability_width': float(group.probability_width.median()),
                'weighted_flag_rate': float(np.average(group.shift_flag, weights=group.sampling_weight)),
            }
            for name, group in records.groupby('campaign_id')
        },
    }
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
