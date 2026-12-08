"""Compare the generic V2 hook against the legacy CIFAR-10 ResNet path."""
import argparse
import json
from pathlib import Path

import torch

from src.fault_injection import inject_single_bit_flip
from src.model import HookedResNet18
from src.v2.adapters import build, sha256
from src.v2.datasets import samples
from src.v2.faults import Fault, Site
from src.v2.instrumentation import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--samples', type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / 'configs/v2/checkpoints.example.json').read_text())['resnet18']
    adapter = build('resnet18', checkpoint=root / config['path'], expected_hash=config['sha256'])
    legacy = HookedResNet18(pretrained=True, cifar_stem=True, device='cpu').eval()
    activations_checked = faults_checked = 0
    with torch.inference_mode():
        for _, image, _ in samples(adapter, args.samples, args.data_dir, 42, False):
            expected, _, activations = legacy.forward_with_features(
                image, store_raw=True, compute_state_features=False,
            )
            observed, snapshots = run(adapter.model, (image,), modules=adapter.sites, capture=True)
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            for stage in adapter.sites:
                site = Site(stage, 0)
                torch.testing.assert_close(snapshots[site], activations[stage], rtol=0, atol=0)
                activations_checked += 1
                for bit in (0, 23, 31):
                    modified = activations[stage].clone()
                    inject_single_bit_flip(modified, 0, 0, 0, 1, bit)
                    expected_fault = legacy.forward_downstream(stage, modified)
                    fault = Fault(site, 0, 1, bit)
                    observed_fault, _ = run(adapter.model, (image,), modules=adapter.sites, fault=fault)
                    torch.testing.assert_close(observed_fault, expected_fault, rtol=0, atol=0, equal_nan=True)
                    faults_checked += 1

    parquet = args.data_dir / 'cifar10_test.parquet'
    print(json.dumps({
        'torch': torch.__version__,
        'device': 'cpu',
        'checkpoint_sha256': adapter.checkpoint_hash,
        'parquet_sha256': sha256(parquet) if parquet.is_file() else None,
        'exact_clean_logit_checks': args.samples,
        'exact_activation_checks': activations_checked,
        'exact_fault_logit_checks': faults_checked,
    }, indent=2))


if __name__ == '__main__':
    main()
