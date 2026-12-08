"""Prepare a balanced, fixed-seed Imagenette validation slice for DeiT-Tiny."""
import argparse
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

from src.v2.adapters import sha256


IMAGENET_CLASSES = {
    'n01440764': 0, 'n02102040': 217, 'n02979186': 482, 'n03000684': 491,
    'n03028079': 497, 'n03394916': 566, 'n03417042': 569, 'n03425413': 571,
    'n03445777': 574, 'n03888257': 701,
}
PREPROCESSING = 'rgb_bicubic_resize248_centercrop224_imagenet_normalize'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--per-class', type=int, default=6)
    parser.add_argument('--exclude-split', type=Path, help='Exclude validation IDs used in a previous pilot')
    parser.add_argument('--imagenet-checkpoint', type=Path, help='Project the pretrained head onto the ten declared classes')
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error('--per-class must be positive')
    transform = Compose([
        Resize(248, interpolation=InterpolationMode.BICUBIC), CenterCrop(224), ToTensor(),
        Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    excluded = set()
    if args.exclude_split:
        excluded = set(json.loads(args.exclude_split.read_text())['image_ids'])
    classes = dict(IMAGENET_CLASSES)
    if args.imagenet_checkpoint:
        classes = {folder: i for i, folder in enumerate(IMAGENET_CLASSES)}
    inputs, labels, ids = [], [], []
    rng = np.random.default_rng(42)
    with tarfile.open(args.archive, 'r:gz') as archive:
        by_class = {label: [] for label in IMAGENET_CLASSES}
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if (member.isfile() and len(parts) == 4 and parts[1] == 'val'
                    and member.name not in excluded and parts[2] in by_class and parts[3].lower().endswith(('.jpg', '.jpeg'))):
                by_class[parts[2]].append(member)
        if any(len(rows) < args.per_class for rows in by_class.values()):
            raise ValueError('Imagenette archive does not include enough images in every validation class')
        selected = []
        for folder, rows in by_class.items():
            ordered = sorted(rows, key=lambda row: row.name)
            for index in rng.choice(len(ordered), args.per_class, replace=False):
                selected.append((ordered[index], classes[folder]))
        for member, label in sorted(selected, key=lambda entry: entry[0].offset):
            with archive.extractfile(member) as stream:
                with Image.open(io.BytesIO(stream.read())) as image:
                    inputs.append(transform(image.convert('RGB')).numpy())
            labels.append(label)
            ids.append(member.name)

    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.output / 'imagenette.npz'
    np.savez(dataset, x=np.asarray(inputs), y=np.asarray(labels), ids=np.asarray(ids))
    metadata = {
        'archive_sha256': sha256(args.archive), 'npz_sha256': sha256(dataset),
        'preprocessing': PREPROCESSING, 'seed': 42, 'per_class': args.per_class,
        'class_map': classes, 'image_ids': ids,
        'excluded_split_sha256': sha256(args.exclude_split) if args.exclude_split else None,
    }
    if args.imagenet_checkpoint:
        checkpoint = torch.load(args.imagenet_checkpoint, map_location='cpu', weights_only=True)
        order = list(IMAGENET_CLASSES.values())
        checkpoint['head.weight'] = checkpoint['head.weight'][order].clone()
        checkpoint['head.bias'] = checkpoint['head.bias'][order].clone()
        derived = args.output / 'imagenette-head.pt'
        torch.save(checkpoint, derived)
        metadata['imagenet_checkpoint_sha256'] = sha256(args.imagenet_checkpoint)
        metadata['imagenette_checkpoint_sha256'] = sha256(derived)
        (args.output / 'checkpoint.json').write_text(json.dumps({
            'deit_tiny_patch16_224': {
                'path': str(derived.resolve()), 'sha256': sha256(derived),
                'preprocessing': PREPROCESSING,
            },
        }, indent=2) + '\n')
    (args.output / 'split.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
