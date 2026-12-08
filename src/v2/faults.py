"""Logical tensor faults. No claim of physical storage-address fidelity."""
from dataclasses import dataclass, asdict
import random
import torch

@dataclass(frozen=True)
class Site:
    module: str
    invocation: int
    path: tuple = ()

@dataclass(frozen=True)
class Fault:
    site: Site
    sample: int
    element: int
    bit: int
    def record(self):
        return asdict(self)
    @classmethod
    def from_record(cls, value):
        s = value['site']
        return cls(Site(s['module'], s['invocation'], tuple(s['path'])), value['sample'], value['element'], value['bit'])


def validate(t):
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.dtype != torch.float32:
        raise TypeError('Only dense strided FP32 activation tensors are supported')
    if t.ndim < 1 or not t.numel() or t.device.type not in ('cpu','cuda'):
        raise ValueError('Expected nonempty batch-first CPU/CUDA tensor')


def flip(t, sample, element, bit):
    """Return an independent contiguous tensor, flipping one logical bit only.

    Rank 1 is interpreted as a batch of scalars; rank >=2 is batch-first.
    Non-contiguous tensors are copied in logical index order, not mutated in place.
    """
    validate(t)
    n = t.numel() // t.shape[0]
    for index, limit in ((sample,t.shape[0]),(element,n),(bit,32)):
        if type(index) is not int or not 0 <= index < limit:
            raise IndexError('Invalid sample, element, or bit index')
    result = t.detach().clone(memory_format=torch.contiguous_format)
    words = result.view(torch.int32).reshape(t.shape[0], n)
    mask = -(1 << 31) if bit == 31 else 1 << bit
    words[sample, element] = words[sample, element] ^ mask
    return result


def sample_fault(site, tensor, rng: random.Random, strategy='uniform', sample=0):
    validate(tensor)
    if not 0 <= sample < tensor.shape[0]:
        raise IndexError('sample out of range')
    groups = (tuple(range(23)), tuple(range(23,31)), (31,))
    natural = (23/32, 8/32, 1/32)
    probs = {'uniform': natural, 'stratified': (1/3,)*3, 'exponent_enriched': (.25,.5,.25)}
    if strategy not in probs:
        raise ValueError('Unsupported bit sampling strategy')
    p = probs[strategy]
    g = rng.choices(range(3), weights=p)[0]
    return Fault(site, sample, rng.randrange(tensor.numel()//tensor.shape[0]), rng.choice(groups[g])), natural[g]/p[g]
