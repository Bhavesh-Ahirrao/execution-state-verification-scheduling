import numpy as np
import pytest
import torch

from experiments.benchmark_v2_matched_budget import reference_statistics, select_replays


@pytest.mark.parametrize('policy', ['random', 'confidence', 'output_deviation'])
def test_policies_respect_exact_budget(policy):
    observed = [torch.tensor([[float(i), 0.]]) for i in range(8)]
    selected = select_replays(observed, policy, 3, np.random.default_rng(42),
                              torch.zeros(2), torch.ones(2))
    assert len(selected) == 8
    assert selected.sum() == 3


@pytest.mark.parametrize('policy', ['confidence', 'output_deviation'])
def test_nonfinite_outputs_rank_first(policy):
    observed = [torch.tensor([[2., -2.]]), torch.tensor([[float('nan'), 0.]])]
    selected = select_replays(observed, policy, 1, np.random.default_rng(42),
                              torch.zeros(2), torch.ones(2))
    assert selected.tolist() == [False, True]


def test_verify_all_is_unbudgeted_reference():
    observed = [torch.zeros(1, 2)] * 3
    assert select_replays(observed, 'verify_all', 1, None, None, None).all()


@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')),
])
def test_reference_statistics_in_deterministic_mode(device):
    reference = torch.tensor([[1., 4.], [2., 4.], [6., 4.], [7., 4.]], device=device)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        center, scale = reference_statistics(reference)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
    assert center.device == scale.device == reference.device
    assert center.dtype == scale.dtype == torch.float64
    assert center.tolist() == [2., 4.]
    assert scale.tolist() == [1., .1]
