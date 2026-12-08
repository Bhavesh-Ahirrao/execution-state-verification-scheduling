"""Logical tensor faults. No claim of physical storage-address fidelity."""
from dataclasses import dataclass, asdict
import random
import torch


# Matching signed storage type, significand bits, exponent bits.
FORMATS = {
    torch.float32: (torch.int32, 23, 8),
    torch.float16: (torch.int16, 10, 5),
    torch.bfloat16: (torch.int16, 7, 8),
    torch.int8: (torch.int8, 7, 0),
}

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


def validate(t, *, dtype=torch.float32):
    if dtype not in FORMATS:
        raise TypeError('Unsupported activation precision')
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.dtype != dtype:
        raise TypeError(f'Expected a dense strided {dtype} activation tensor')
    if t.ndim < 1 or not t.numel() or t.device.type not in ('cpu', 'cuda'):
        raise ValueError('Expected nonempty batch-first CPU/CUDA tensor')


def flip(t, sample, element, bit, *, dtype=torch.float32):
    """Return a contiguous copy with exactly one logical bit flipped.

    Rank one is a batch of scalars. Additional precisions require explicit
    opt-in. INT8 is a raw signed tensor, without affine quantization metadata.
    """
    validate(t, dtype=dtype)
    storage, significand, exponent = FORMATS[dtype]
    sign_bit = significand + exponent
    n = t.numel() // t.shape[0]
    for index, limit in ((sample, t.shape[0]), (element, n), (bit, sign_bit + 1)):
        if type(index) is not int or not 0 <= index < limit:
            raise IndexError('Invalid sample, element, or bit index')
    result = t.detach().clone(memory_format=torch.contiguous_format)
    words = result.view(storage).reshape(t.shape[0], n)
    mask = -(1 << sign_bit) if bit == sign_bit else 1 << bit
    words[sample, element] = words[sample, element] ^ mask
    return result


def sample_fault(site, tensor, rng: random.Random, strategy='uniform', sample=0, *, dtype=torch.float32):
    validate(tensor, dtype=dtype)
    if not 0 <= sample < tensor.shape[0]:
        raise IndexError('sample out of range')
    _, significand, exponent = FORMATS[dtype]
    sign_bit = significand + exponent
    elements = tensor.numel() // tensor.shape[0]
    if dtype == torch.int8:
        if strategy != 'uniform':
            raise ValueError('Raw INT8 supports uniform bit sampling only')
        return Fault(site, sample, rng.randrange(elements), rng.randrange(sign_bit + 1)), 1.0
    groups = (tuple(range(significand)), tuple(range(significand, sign_bit)), (sign_bit,))
    natural = tuple(len(group) / (sign_bit + 1) for group in groups)
    probs = {'uniform': natural, 'stratified': (1/3,)*3, 'exponent_enriched': (.25,.5,.25)}
    if strategy not in probs:
        raise ValueError('Unsupported bit sampling strategy')
    p = probs[strategy]
    g = rng.choices(range(3), weights=p)[0]
    return Fault(site, sample, rng.randrange(elements), rng.choice(groups[g])), natural[g]/p[g]
