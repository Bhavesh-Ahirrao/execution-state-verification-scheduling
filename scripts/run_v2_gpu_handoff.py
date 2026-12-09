"""Run the V2 laptop benchmark with resumable, isolated stages."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

from scripts.prepare_v2_gpu_inputs import DATASET, DATA_SHA, MOBILE_SHA, PREPROCESSING
from scripts.prepare_v2_gpu_inputs import RESNET, RESNET_SHA, ROOT, digest, require_digest


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def run_stage(root, name, command, env):
    marker = root / name / 'completed.json'
    if marker.exists():
        previous = json.loads(marker.read_text(encoding='utf-8'))
        previous_dir = marker.parent / previous['attempt']
        if all((previous_dir / relative).is_file()
               and digest(previous_dir / relative) == expected
               for relative, expected in previous['files'].items()):
            print(f'Already completed: {name}', flush=True)
            return
        raise ValueError(f'The completed stage was modified: {marker.parent}')
    stage = marker.parent
    stage.mkdir(exist_ok=True)
    index = 1
    while (stage / f'attempt-{index:03d}').exists():
        index += 1
    attempt = stage / f'attempt-{index:03d}'
    attempt.mkdir()
    args = [sys.executable, *[str(attempt / 'results') if item == '{output}' else item for item in command]]
    write_json(attempt / 'command.json', args)
    print(f'Running {name}. Log: {attempt / "run.log"}', flush=True)
    with (attempt / 'run.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, check=False)
    if result.returncode:
        raise RuntimeError(f'{name} failed ({result.returncode}). See {attempt / "run.log"}')
    files = {path.relative_to(attempt).as_posix(): digest(path)
             for path in sorted(attempt.rglob('*')) if path.is_file()}
    write_json(marker, {'attempt': attempt.name, 'files': files})


def stage_commands(args):
    model = 'mobilenet_v3_small'
    checkpoint = str(args.manifest)
    results = {'tests': ['-m', 'pytest', '-q']}
    if args.profile == 'full':
        results.update({
            'legacy-primary': ['-m', 'experiments.run_experiment', '--num-samples', '500',
                               '--injections-per-sample', '4', '--batch-size', '64',
                               '--random-seed', '42', '--output-dir', '{output}'],
            'legacy-rigorous': ['-m', 'scripts.run_rigorous_validation_suite', '--num-samples', '1000',
                                '--injections-per-sample', '4', '--batch-size', '64',
                                '--seed', '42', '--output-dir', '{output}'],
        })
    runtime_options = (['--reference-offset', '1400', '--reference-inputs', '80', '--offset', '1480',
                        '--inputs', '264', '--draws', '8', '--seed', '1051']
                       if args.profile == 'full' else ['--inputs', '12', '--draws', '2'])
    results['runtime-matched'] = ['-m', 'experiments.benchmark_v2_matched_budget',
                                  '--checkpoint', checkpoint, '--device', args.device,
                                  '--output', '{output}', *runtime_options]
    modes = ['float16', 'bfloat16'] if args.precision == 'both' else ['float16']
    for precision in modes:
        results[precision] = ['-m', 'experiments.run_v2', '--models', model,
                              '--checkpoints', checkpoint, '--device', args.device, '--activation-dtype',
                              precision, '--samples', '40' if args.profile == 'full' else '4',
                              '--sample-offset', '1750', '--injections', '4', '--seed', '523',
                              '--campaign-id', f'CIFAR10-{args.device}-{precision}', '--recovery',
                              '--min-clean-accuracy', '.35', '--output', '{output}']
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'configs/v2/checkpoints.local.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--profile', choices=('smoke', 'full'), default='smoke')
    parser.add_argument('--precision', choices=('both', 'fp16'), default='both')
    args = parser.parse_args()
    if args.profile == 'full' and args.device != 'cuda':
        parser.error('The full historical reproduction requires CUDA')
    args.manifest = args.manifest.resolve()
    output = args.output.resolve()

    env = os.environ.copy()
    env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', MPLBACKEND='Agg', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    os.environ.update(env)
    import torch

    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA is unavailable. Install CUDA-enabled PyTorch and check the NVIDIA driver.')
        if args.precision == 'both' and not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error('Native BF16 is unavailable. Use --precision fp16 and record the BF16 gap.')
        a = torch.ones(2, 2, device='cuda')
        torch.mm(a, a)
        torch.cuda.synchronize()

    require_digest(DATASET, DATA_SHA)
    require_digest(RESNET, RESNET_SHA)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    for name, expected in (('resnet18', RESNET_SHA), ('mobilenet_v3_small', MOBILE_SHA)):
        entry = manifest[name]
        if entry['preprocessing'] != PREPROCESSING or entry['sha256'].lower() != expected:
            parser.error(f'Manifest does not pin the expected checkpoint and preprocessing for {name}')
        require_digest(ROOT / entry['path'], expected)

    distribution_names = ('torch', 'torchvision', 'numpy', 'pandas', 'scikit-learn', 'scipy',
                          'pyarrow', 'pytest', 'pillow', 'matplotlib')
    commands = stage_commands(args)
    provenance = {
        'profile': args.profile, 'device': args.device, 'precision': args.precision,
        'python': sys.version, 'packages': {name: importlib.metadata.version(name)
                                           for name in distribution_names},
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'code_sha256': {
            path.relative_to(ROOT).as_posix(): digest(path)
            for directory in ('src', 'experiments', 'scripts', 'tests')
            for path in sorted((ROOT / directory).rglob('*.py'))
        },
        'manifest_sha256': digest(args.manifest), 'dataset_sha256': DATA_SHA,
        'commands': commands,
    }
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / 'run.lock', timeout=0):
        manifest_path = output / 'run.json'
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text(encoding='utf-8'))
            if existing != provenance:
                raise ValueError('Run configuration, source, or environment changed. Use a new output directory.')
        else:
            write_json(manifest_path, provenance)
        for name, command in commands.items():
            run_stage(output, name, command, env)
    print(f'Completed all configured stages: {output}', flush=True)


if __name__ == '__main__':
    main()
