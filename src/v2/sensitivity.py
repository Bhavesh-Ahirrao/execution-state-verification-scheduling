"""Offline finite-difference probes of downstream logit sensitivity."""
import torch

from .instrumentation import run


SENSITIVITY = ("probe_logit_rms_slope", "probe_margin_abs_slope")


def probe(adapter, x, site, activation, clean_logits, seed):
    """Measure a central difference along one reproducible Rademacher direction.

    The margin uses the same clean top-two classes in both forwards. The
    perturbation scale is 0.1% of the clean activation RMS, with a unit-scale
    floor. Both forwards require a trusted clean input and model.
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, activation.shape, generator=rng, dtype=torch.int8)
    direction = signs.to(device=activation.device, dtype=torch.float64) * 2 - 1
    step = max(1.0, float(activation.double().square().mean().sqrt())) * 0.001
    delta = direction * step

    def logits_at(offset):
        output, _ = run(
            adapter.model, (x,), modules=adapter.sites,
            intervention=(site, lambda value: (value.double() + offset).to(value.dtype)),
        )
        return adapter.logits(output).double()

    slope = (logits_at(delta) - logits_at(-delta)) / (2 * step)
    if not torch.isfinite(slope).all():
        raise ValueError("Sensitivity probe produced nonfinite logits")
    top_two = clean_logits[0].topk(2).indices
    margin_slope = slope[0, top_two[0]] - slope[0, top_two[1]]
    return dict(zip(SENSITIVITY, (float(slope.square().mean().sqrt()), float(margin_slope.abs()))))
