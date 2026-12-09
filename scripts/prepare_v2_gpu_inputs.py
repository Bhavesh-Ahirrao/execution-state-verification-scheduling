"""Download and verify the inputs required by the V2 GPU handoff."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from filelock import FileLock


ROOT = Path(__file__).resolve().parents[1]
RESNET_SHA = 'f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a'
DATA_SHA = '841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de'
MOBILE_SHA = '9f8ccb80950773b7ec1345c57f697dd2d82cb1d816d77e5d5f993b4257a8932d'
PREPROCESSING = 'cifar10_mean_04914_04822_04465_std_02023_01994_02010'
RESNET = ROOT / 'models/resnet18_cifar10.pth'
DATASET = ROOT / 'data/cifar10_test.parquet'
MOBILE = ROOT / 'checkpoints/v2/cifar10-mobilenet-v3-small.pt'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch for {path}. Move the file aside and retry.')


def install(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_name(path.name + '.lock')):
        if path.exists():
            require_digest(path, expected)
            return
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / path.name
            with urlopen(url, timeout=60) as response, temp.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            require_digest(temp, expected)
            # Same-volume rename publishes only verified bytes without a hard link.
            temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'configs/v2/checkpoints.local.json')
    args = parser.parse_args()
    require_digest(MOBILE, MOBILE_SHA)
    install(RESNET, 'https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin', RESNET_SHA)
    install(DATASET, 'https://huggingface.co/api/datasets/uoft-cs/cifar10/parquet/plain_text/test/0.parquet', DATA_SHA)
    manifest = {
        name: {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha, 'preprocessing': PREPROCESSING}
        for name, path, sha in (
            ('resnet18', RESNET, RESNET_SHA), ('mobilenet_v3_small', MOBILE, MOBILE_SHA)
        )
    }
    try:
        with args.manifest.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2)
            stream.write('\n')
    except FileExistsError:
        if json.loads(args.manifest.read_text(encoding='utf-8')) != manifest:
            raise SystemExit(f'Existing manifest differs: {args.manifest}')
    print(f'All inputs verified. Manifest: {args.manifest}')


if __name__ == '__main__':
    main()
