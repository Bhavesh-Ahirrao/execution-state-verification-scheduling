"""Legacy-compatible classification harm definition, with finite checks."""
import torch

def harm(clean, faulty, tau_inf=2., tau_rel=.2):
    if clean.ndim!=2 or clean.shape!=faulty.shape or clean.shape[0]!=1 or not torch.isfinite(clean).all():
        raise ValueError('Expected one finite clean classification logit vector and matching faulty shape')
    nonfinite=not bool(torch.isfinite(faulty).all())
    if nonfinite:
        return dict(is_harmful=1, nonfinite=1, prediction_changed=None, max_disturbance=None, relative_disturbance=None)
    d=clean.double()-faulty.double(); maxd=float(d.abs().max()); rel=float(d.norm()/(clean.double().norm()+1e-7))
    changed=int(clean.argmax()!=faulty.argmax())
    return dict(is_harmful=int(changed or maxd>=tau_inf or rel>=tau_rel),nonfinite=0,prediction_changed=changed,max_disturbance=maxd,relative_disturbance=rel)
