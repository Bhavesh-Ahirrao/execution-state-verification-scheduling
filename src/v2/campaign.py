"""Independent single-sample, single-transient-fault campaigns."""
import hashlib, json, random, time
import torch
from .adapters import Adapter
from .faults import sample_fault
from .instrumentation import run
from .features import features,oracle
from .metrics import harm
from .sensitivity import probe


def timed(fn,device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize(device)
    start=time.perf_counter(); result=fn()
    if torch.device(device).type=='cuda': torch.cuda.synchronize(device)
    return result,(time.perf_counter()-start)*1000


def profile(adapter: Adapter, samples, campaign_id, dataset_id, seed=42, injections=4, strategy='exponent_enriched', recovery=False, *, sensitivity=False):
    if not campaign_id or not dataset_id or injections<1: raise ValueError('Invalid campaign metadata')
    rng=random.Random(seed); model=adapter.model; device=next(model.parameters()).device
    named=dict(model.named_modules()); rows=[]; seen=set()
    for sample_id,x,label in samples:
        if str(sample_id) in seen: raise ValueError('Duplicate sample identity')
        seen.add(str(sample_id)); adapter.validate_input(x)
        if x.shape[0]!=1: raise ValueError('Reference campaign uses single-sample batches')
        digest=hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        x=x.to(device)
        # Warmup occurs before timed measurements; run determinism check.
        with torch.inference_mode():
            plain=adapter.logits(model(x))
        (clean,snap),clean_ms=timed(lambda:run(model,(x,),modules=adapter.sites,capture=True),device)
        clean=adapter.logits(clean)
        if not torch.equal(plain,clean): raise RuntimeError('Clean reference not deterministic')
        eligible=[(s,t) for s,t in snap.items() if t.shape[0]==1 and (s.module!='rnn' or s.path==(0,))]
        if not eligible: raise ValueError('No supported observation points executed')
        probes = {}
        for j in range(injections):
            k=rng.randrange(len(eligible)); site,t=eligible[k]; f,w=sample_fault(site,t,rng,strategy,0)
            feat,feat_ms=timed(lambda:features(t,named[site.module],(k+1)/len(eligible)),device)
            if sensitivity:
                if site not in probes:
                    probe_seed = int.from_bytes(hashlib.sha256(f"{seed}:{digest}:{site}".encode()).digest()[:8], "big")
                    measurements, probe_ms = timed(lambda: probe(adapter, x, site, t, clean, probe_seed), device)
                    probes[site] = measurements
                else:
                    probe_ms = 0.0
                feat.update(probes[site], probe_ms=probe_ms)
            (out,_),fault_ms=timed(lambda:run(model,(x,),modules=adapter.sites,fault=f),device)
            outcome=harm(clean,adapter.logits(out)); replay_ms=None; recovered=None
            if recovery:
                (replay,_),replay_ms=timed(lambda:run(model,(x,),modules=adapter.sites),device)
                # A trusted replay is assumed fault-free; output is replaced, not a hardware repair.
                recovered=bool(torch.equal(adapter.logits(replay),clean))
            rows.append(dict(campaign_id=campaign_id,model_id=adapter.name,checkpoint_hash=adapter.checkpoint_hash,dataset_id=dataset_id,sample_id=str(sample_id),group_id=f'{dataset_id}:{sample_id}',input_sha256=digest,synthetic=adapter.synthetic_only,draw_id=j,module_path=site.module,invocation=site.invocation,tensor_path=json.dumps(site.path),tensor_shape=json.dumps(list(t.shape)),fault_element=f.element,bit_pos=f.bit,bit_sampling=strategy,sampling_weight=w,site_probability=1/len(eligible),clean_prediction=int(clean.argmax()),label=int(label),clean_ms=clean_ms,feature_ms=feat_ms,fault_ms=fault_ms,replay_ms=replay_ms,recovered=recovered,**feat,**oracle(clean),**outcome))
    return rows
