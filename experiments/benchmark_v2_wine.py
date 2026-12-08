"""Train a tabular classifier and profile two disjoint UCI Wine test subsets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.v2.adapters import build, sha256
from src.v2.campaign import profile
from src.v2.validation import independent_campaign_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--injections', type=int, default=12)
    args = parser.parse_args()
    if min(args.epochs, args.injections) < 1:
        parser.error('Epochs and injection count must be positive')

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    wine = load_wine()
    train, test = train_test_split(
        np.arange(len(wine.target)), test_size=0.30, random_state=42, stratify=wine.target,
    )
    campaign_a, campaign_b = train_test_split(
        test, test_size=0.5, random_state=43, stratify=wine.target[test],
    )
    scaler = StandardScaler().fit(wine.data[train])
    standardized = scaler.transform(wine.data).astype(np.float32)
    inputs = torch.from_numpy(np.pad(standardized, ((0, 0), (0, 3))))
    labels = torch.from_numpy(wine.target)

    model = build('mlp', classes=3, synthetic=True).model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(args.epochs):
        for ids in torch.randperm(len(train)).split(32):
            batch = train[ids.numpy()]
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(inputs[batch]), labels[batch])
            loss.backward()
            optimizer.step()

    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / 'checkpoint.pt'
    torch.save(model.state_dict(), checkpoint)
    digest = sha256(checkpoint)
    adapter = build('mlp', classes=3, checkpoint=checkpoint, expected_hash=digest)
    with torch.inference_mode():
        accuracy = float((adapter.model(inputs[test]).argmax(dim=1) == labels[test]).float().mean())
    preprocessing = 'uci_wine_standardized_train_only_pad_three_zeros'
    np.savez(args.output / 'heldout.npz', x=inputs[test].numpy(), y=wine.target[test], ids=test)
    split = {name: ids.tolist() for name, ids in {
        'train': train, 'test': test, 'campaign_a': campaign_a, 'campaign_b': campaign_b,
    }.items()}
    (args.output / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    (args.output / 'checkpoint_manifest.json').write_text(json.dumps({
        'mlp': {'path': str(checkpoint.resolve()), 'sha256': digest, 'preprocessing': preprocessing},
    }, indent=2) + '\n')

    rows = []
    for name, ids, seed in [('WINE-PILOT-A', campaign_a, 101), ('WINE-PILOT-B', campaign_b, 202)]:
        samples = ((i, inputs[i:i + 1], int(labels[i])) for i in ids)
        rows.extend(profile(
            adapter, samples, name, 'uci-wine:heldout', seed=seed,
            injections=args.injections, recovery=True, sensitivity=True,
        ))
    frame = pd.DataFrame(rows)
    independent_campaign_split(frame, 'WINE-PILOT-A', 'WINE-PILOT-B')
    records = args.output / 'records.csv'
    frame.to_csv(records, index=False)
    source_files = [*Path('src/v2').glob('*.py'), Path(__file__)]
    summary = {
        'dataset': 'UCI Wine recognition via sklearn.datasets.load_wine',
        'torch': torch.__version__,
        'scikit_learn': sklearn.__version__,
        'training_seed': 42,
        'fault_seeds': [101, 202],
        'epochs': args.epochs,
        'injections_per_input': args.injections,
        'train_inputs': len(train),
        'test_inputs': len(test),
        'clean_test_accuracy': accuracy,
        'preprocessing': preprocessing,
        'training_feature_mean': scaler.mean_.tolist(),
        'training_feature_scale': scaler.scale_.tolist(),
        'checkpoint_sha256': digest,
        'records_sha256': sha256(records),
        'split_sha256': sha256(args.output / 'split.json'),
        'heldout_sha256': sha256(args.output / 'heldout.npz'),
        'source_sha256': {str(path): sha256(path) for path in source_files},
        'campaigns': {
            name: {'input_groups': int(group.group_id.nunique()), 'rows': len(group),
                   'harms': int(group.is_harmful.sum()), 'replay_matches': int(group.recovered.sum())}
            for name, group in frame.groupby('campaign_id')
        },
    }
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary['campaigns'], indent=2))


if __name__ == '__main__':
    main()
