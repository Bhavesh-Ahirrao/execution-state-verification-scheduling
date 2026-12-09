import os

import pytest
import torch

from scripts.prepare_v2_gpu_inputs import digest, install
from scripts.run_v2_gpu_handoff import run_stage
from src.v2.faults import flip


def test_input_install_checks_digest_before_publishing(tmp_path, monkeypatch):
    def reject_hard_link(*args, **kwargs):
        raise PermissionError('Hard links are unavailable')

    monkeypatch.setattr(os, 'link', reject_hard_link)
    source = tmp_path / 'original'
    source.write_bytes(b'known bytes')
    destination = tmp_path / 'models' / 'checkpoint'
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        install(destination, source.as_uri(), '0' * 64)
    assert not destination.exists()
    install(destination, source.as_uri(), digest(source))
    install(destination, source.as_uri(), digest(source))
    assert destination.read_bytes() == source.read_bytes()
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        install(destination, source.as_uri(), '0' * 64)
    assert destination.read_bytes() == source.read_bytes()


def test_stage_resume_and_artifact_integrity(tmp_path):
    command = ['-c', 'print("done")']
    run_stage(tmp_path, 'example', command, os.environ.copy())
    stage = tmp_path / 'example'
    run_stage(tmp_path, 'example', command, os.environ.copy())
    assert not (stage / 'attempt-002').exists()
    (stage / 'attempt-001' / 'run.log').write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='completed stage was modified'):
        run_stage(tmp_path, 'example', command, os.environ.copy())


def test_failed_attempt_is_preserved_and_retried(tmp_path):
    command = ['-c', 'raise SystemExit(2)']
    with pytest.raises(RuntimeError, match='failed'):
        run_stage(tmp_path, 'example', command, os.environ.copy())
    run_stage(tmp_path, 'example', ['-c', 'print("done")'], os.environ.copy())
    stage = tmp_path / 'example'
    assert (stage / 'attempt-001' / 'run.log').exists()
    assert (stage / 'attempt-002' / 'run.log').read_text().strip() == 'done'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware required')
@pytest.mark.parametrize(('dtype', 'sign_bit'), [(torch.float32, 31), (torch.float16, 15), (torch.bfloat16, 15)])
def test_cuda_bit_flip_preserves_input(dtype, sign_bit):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip('Native CUDA BF16 unavailable')
    original = torch.tensor([[1, 2]], device='cuda', dtype=dtype)
    result = flip(original, 0, 1, sign_bit, dtype=dtype)
    assert result.cpu().tolist() == [[1, -2]]
    assert original.cpu().tolist() == [[1, 2]]
