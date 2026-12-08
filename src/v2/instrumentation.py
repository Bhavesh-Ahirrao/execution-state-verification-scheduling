"""Scoped full-forward reference instrumentation for supported eager models."""
from collections import defaultdict
from contextlib import ExitStack
import torch
from .faults import Site, Fault, flip, validate


def leaves(x, path=()):
    if isinstance(x, torch.Tensor):
        yield path, x
    elif type(x) in (tuple,list):
        for i, v in enumerate(x):
            yield from leaves(v, path+(i,))
    elif type(x) is dict:
        for k, v in x.items():
            if not isinstance(k,str):
                raise TypeError('Only string dictionary keys supported')
            yield from leaves(v, path+(k,))


def replace(x, path, y):
    if not path:
        return y
    k,*rest = path
    if type(x) is dict:
        return {i: replace(v,rest,y) if i==k else v for i,v in x.items()}
    if type(x) in (list,tuple):
        vals = [replace(v,rest,y) if i==k else v for i,v in enumerate(x)]
        return tuple(vals) if type(x) is tuple else vals
    raise TypeError('Unsupported structured output')


def run(model, args, kwargs=None, *, modules=None, capture=False, fault=None, intervention=None, dtype=torch.float32):
    """One eager forward with optional snapshots and one output modification.

    An intervention is a (Site, transform) pair for offline sensitivity probes.
    Pass dtype explicitly to inspect or flip an additional activation precision.

    Supports plain tuple/list/dict outputs, batch-first tensors. Model must be in
    eval mode. Adapter is responsible for selecting valid, non-aliased sites.
    No global hooks, concurrent calls or compiled models supported.
    """
    if any(m.training for m in model.modules()):
        raise ValueError('Call eval() before instrumentation')
    named = dict(model.named_modules())
    names = list(modules) if modules is not None else [n for n,m in named.items() if n and not list(m.children())]
    if len(names) != len(set(names)) or not names or any(n not in named or not n for n in names):
        raise ValueError('Invalid observation point selection')
    if fault is not None and intervention is not None:
        raise ValueError('Choose one output modification')
    target = fault.site if fault is not None else intervention[0] if intervention else None
    if target is not None and target.module not in names:
        raise ValueError('Modification site not selected')
    counters = defaultdict(int)
    snapshots = {}
    applied = 0
    def hook(name):
        def fn(m, inp, out):
            nonlocal applied
            i = counters[name]; counters[name] += 1
            applied_here = False
            tensors = list(leaves(out))
            for path,t in tensors:
                site = Site(name,i,path)
                if capture:
                    try: validate(t, dtype=dtype)
                    except (TypeError, ValueError): continue
                    snapshots[site] = t.detach().clone()
                if site == target:
                    # Returning a copy cannot preserve storage aliasing; reject
                    # obvious multi-output aliases rather than silently changing semantics.
                    if any(p != path and u.device==t.device and u.untyped_storage().data_ptr()==t.untyped_storage().data_ptr() for p,u in tensors):
                        raise ValueError('Aliased structured output is unsupported')
                    if fault is not None:
                        replacement = flip(t, fault.sample, fault.element, fault.bit, dtype=dtype)
                    else:
                        replacement = intervention[1](t)
                    out = replace(out, path, replacement)
                    applied += 1
                    applied_here = True
            return out if applied_here else None
        return fn
    with ExitStack() as stack, torch.inference_mode():
        for n in names:
            h = named[n].register_forward_hook(hook(n)); stack.callback(h.remove)
        result = model(*args,**(kwargs or {}))
    if target is not None and applied != 1:
        raise ValueError(f'Expected exactly one output modification, got {applied}')
    return result,snapshots
