"""Train small V2 classifiers on local AG News, FSDD, or UCR ECG200 data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import wave

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.v2.adapters import build, sha256
from src.v2.campaign import profile
from src.v2.validation import independent_campaign_split


SPECS = {
    'ag-news': ('text_lstm', 4, .32),
    'fsdd': ('audio_cnn', 10, .20),
    'ecg200': ('lstm', 2, .70),
    'ecg5000': ('lstm', 5, .70),
}


def validation_split(labels):
    return train_test_split(
        np.arange(len(labels)), test_size=.2, stratify=labels, random_state=42,
    )


def load_news(root):
    paths = [root / f'ag-news-{split}.parquet' for split in ('train', 'test')]
    source, heldout = (pd.read_parquet(path, columns=['text', 'label']) for path in paths)
    source = source.sample(n=min(16_000, len(source)), random_state=42)
    labels = source.label.to_numpy(copy=True)
    fit, validation = validation_split(labels)
    words = [re.findall(r'[a-z]+', text.lower())[:12] for text in source.text]
    counts = Counter(word for i in fit for word in words[i])
    vocab = {word: i + 2 for i, (word, _) in enumerate(counts.most_common(126))}

    def encode(documents):
        encoded = np.zeros((len(documents), 12), dtype=np.int64)
        for i, words in enumerate(documents):
            ids = [vocab.get(word, 1) for word in words]
            if ids:
                encoded[i, -len(ids):] = ids
        return encoded

    test_words = [re.findall(r'[a-z]+', text.lower())[:12] for text in heldout.text]
    return (
        encode(words), labels, source.index.map(str).to_numpy(), fit, validation,
        encode(test_words), heldout.label.to_numpy(), heldout.index.map(str).to_numpy(),
        {'tokenizer': 'first 12 ASCII word tokens, left zero pad', 'vocabulary': vocab},
        paths,
    )


def load_ecg(root, dataset):
    paths = [root / f'{dataset.upper()}_{split}.txt' for split in ('TRAIN', 'TEST')]
    source, test = map(np.loadtxt, paths)
    class_labels, labels = np.unique(source[:, 0], return_inverse=True)
    if not np.isin(test[:, 0], class_labels).all():
        raise ValueError("Unexpected label in ECG test partition")
    fit, validation = validation_split(labels)
    mean, scale = source[fit, 1:].mean(), source[fit, 1:].std()

    def encode(frame):
        values = (frame[:, 1:] - mean) / scale
        if values.shape[1] != 96:
            grid = np.linspace(0, values.shape[1] - 1, 96)
            positions = np.arange(values.shape[1])
            values = np.stack([np.interp(grid, positions, row) for row in values])
        beats = values.reshape(-1, 12, 8)
        return np.pad(beats, ((0, 0), (0, 0), (0, 8))).astype(np.float32)

    return (
        encode(source), labels, np.arange(len(source)).astype(str), fit, validation,
        encode(test), np.searchsorted(class_labels, test[:, 0]), np.arange(len(test)).astype(str),
        {'encoding': '96 linearly spaced readings in 12 frames, each zero-padded to 16',
         'class_labels': class_labels.tolist(),
         'fit_mean': float(mean), 'fit_scale': float(scale)},
        paths,
    )


def spectrum(path):
    with wave.open(str(path), 'rb') as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 8000):
            raise ValueError(f'Expected mono 16-bit 8 kHz FSDD input: {path.name}')
        signal = np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2').astype(float)
    if not signal.size:
        raise ValueError(f'Empty clip: {path.name}')
    # Average short-time spectra so clip length and silence do not determine input shape.
    padded = np.pad(signal, (0, max(256 - len(signal), 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 256)[::128]
    power = np.square(np.abs(np.fft.rfft(windows * np.hanning(256), axis=-1)))[:, 1:]
    log_power = np.log1p(power.mean(axis=0))
    return ((log_power - log_power.mean()) / max(log_power.std(), 1e-8)).astype(np.float32)


def load_audio(root):
    paths = sorted(root.glob('*.wav'))
    if not paths:
        raise ValueError('Supply the FSDD recordings directory')
    metadata = [path.stem.split('_') for path in paths]
    speakers = np.array([row[1] for row in metadata])
    ordered = sorted(set(speakers))
    if len(ordered) < 3:
        raise ValueError('Need at least three disjoint speakers')
    source = speakers != ordered[-1]
    fit = np.flatnonzero(speakers[source] != ordered[-2])
    validation = np.flatnonzero(speakers[source] == ordered[-2])
    x = np.stack([spectrum(path) for path in paths])[:, None, :]
    y = np.array([int(row[0]) for row in metadata])
    ids = np.array([path.stem for path in paths])
    return (
        x[source], y[source], ids[source], fit, validation,
        x[~source], y[~source], ids[~source],
        {'encoding': '128 standardized log-power bins from 256-sample Hann frames',
         'training_speakers': ordered[:-2], 'validation_speaker': ordered[-2],
         'test_speaker': ordered[-1]},
        paths,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=SPECS, required=True)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--injections', type=int, default=8)
    parser.add_argument('--spectral-model', action='store_true', help='Use frequency-position-preserving FSDD adapter')
    parser.add_argument('--heldout-batch', type=int, default=0, help='Select a disjoint batch of up to 100 official test inputs')
    args = parser.parse_args()
    if min(args.epochs, args.injections) < 1:
        parser.error('Epochs and injections must be positive')
    if args.spectral_model and args.dataset != 'fsdd':
        parser.error('--spectral-model is for FSDD')
    if args.heldout_batch < 0:
        parser.error('--heldout-batch must be nonnegative')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model_name, classes, gate = SPECS[args.dataset]
    if args.spectral_model:
        model_name = 'audio_spectral_cnn'
    if args.dataset.startswith('ecg'):
        loaded = load_ecg(args.data, args.dataset)
    else:
        load = load_news if args.dataset == 'ag-news' else load_audio
        loaded = load(args.data)
    x, y, source_ids, fit, validation, test_x, test_y, test_ids, preprocessing, paths = loaded

    model = build(model_name, classes=classes, synthetic=True).model
    x, y = torch.from_numpy(x), torch.from_numpy(y).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / 'checkpoint.pt'
    best = -1
    validation_history = []
    for _ in range(args.epochs):
        model.train()
        for indices in torch.from_numpy(fit)[torch.randperm(len(fit))].split(64):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            accuracy = float((model(x[validation]).argmax(dim=1) == y[validation]).float().mean())
        validation_history.append(accuracy)
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), checkpoint)
    hashes = {path.name: sha256(path) for path in paths}
    source_digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    summary = {
        'dataset': args.dataset, 'model': model_name, 'torch': torch.__version__,
        'source_hashes_digest': source_digest, 'source_file_count': len(paths),
        'source_file_hashes': hashes if len(hashes) <= 2 else None,
        'preprocessing': preprocessing, 'seed': 42, 'epochs': args.epochs,
        'validation_gate': gate, 'validation_accuracy': best,
        'validation_history': validation_history, 'checkpoint_sha256': sha256(checkpoint),
        'heldout_batch': args.heldout_batch, 'training_rows': len(fit), 'validation_rows': len(validation),
    }
    if best >= gate:
        adapter = build(model_name, classes=classes, checkpoint=checkpoint,
                        expected_hash=summary['checkpoint_sha256'])
        start = 100 * args.heldout_batch
        indices = np.random.default_rng(202).permutation(len(test_y))[start:start + 100]
        if len(indices) < 2:
            raise ValueError('Held-out batch needs at least two inputs')
        summary['heldout_ids'] = test_ids[indices].tolist()
        test_x = torch.from_numpy(test_x)
        with torch.inference_mode():
            prediction = adapter.model(test_x[indices]).argmax(dim=1).numpy()
        accuracy = float((prediction == test_y[indices]).mean())
        summary['heldout_clean_accuracy'] = accuracy
        if accuracy >= gate:
            rows = []
            for campaign, part, seed in zip(('A', 'B'), np.array_split(indices, 2), (101, 202)):
                items = ((test_ids[i], test_x[i:i + 1], int(test_y[i])) for i in part)
                rows.extend(profile(adapter, items, campaign, f'{args.dataset}:test', seed=seed,
                                    injections=args.injections, recovery=True))
            records = pd.DataFrame(rows)
            independent_campaign_split(records, 'A', 'B')
            record_path = args.output / 'records.csv'
            records.to_csv(record_path, index=False)
            summary.update({
                'records_sha256': sha256(record_path), 'fault_seeds': [101, 202],
                'heldout_rows': len(indices), 'injections': len(records),
                'harms': int(records.is_harmful.sum()), 'replay_matches': int(records.recovered.sum()),
            })
            split = {
                'training': source_ids[fit].tolist(), 'validation': source_ids[validation].tolist(),
                'campaign_a': test_ids[np.array_split(indices, 2)[0]].tolist(),
                'campaign_b': test_ids[np.array_split(indices, 2)[1]].tolist(),
            }
            (args.output / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
            summary['split_sha256'] = sha256(args.output / 'split.json')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print({key: summary.get(key) for key in (
        'dataset', 'validation_accuracy', 'heldout_clean_accuracy', 'injections', 'harms',
    )})


if __name__ == '__main__':
    main()
