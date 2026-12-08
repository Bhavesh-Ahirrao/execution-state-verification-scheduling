"""Observed pre-injection summaries; not assumed available before a real memory fault."""
import torch

STATIC=('depth','log_elements','log_parameters','weight_rms')
STATE=('rms','std','zero_fraction','max_abs','q90_abs','q99_abs','exponent_mean','exponent_std','exponent_high_fraction')
ORACLE=('clean_confidence','clean_margin','clean_entropy')
DEPLOYABLE=STATIC+STATE


def features(t, module, depth, sample=0):
    x=t[sample].detach().reshape(-1).float().contiguous()
    if not x.numel() or not torch.isfinite(x).all(): raise ValueError('Nonfinite or empty clean state')
    # FP64 accumulator avoids overflow on extreme finite FP32 inputs.
    z=x.double(); a=z.abs(); q=torch.quantile(a,torch.tensor([.9,.99],device=z.device,dtype=z.dtype))
    e=((x.view(torch.int32)>>23)&255).double()
    p=[p.detach().double() for p in module.parameters()]
    n=sum(v.numel() for v in p)
    return dict(zip(DEPLOYABLE, map(float,[depth,torch.log1p(torch.tensor(x.numel(),dtype=torch.float64)),torch.log1p(torch.tensor(n,dtype=torch.float64)),(sum(v.square().sum().item() for v in p)/max(n,1))**.5,z.square().mean().sqrt(),z.std(unbiased=False),(z==0).double().mean(),a.max(),q[0],q[1],e.mean(),e.std(unbiased=False),(e>=128).double().mean()])))


def oracle(logits):
    p=logits.double().softmax(-1)[0]; top=p.topk(2).values
    return dict(zip(ORACLE,map(float,[top[0],top[0]-top[1],-(p*p.clamp_min(1e-300).log()).sum()/torch.log(torch.tensor(p.numel(),dtype=torch.float64))])))
