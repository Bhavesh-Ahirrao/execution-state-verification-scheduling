import json, random
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from src.v2.faults import Site, Fault, flip, sample_fault
from src.v2.instrumentation import run
from src.v2.adapters import build
from src.v2.features import DEPLOYABLE,ORACLE,features
from src.v2.risk import RiskModel,grouped_split,calibrate_threshold,empirical
from src.v2.campaign import profile
from src.v2.metrics import harm

torch.set_num_threads(1)
@pytest.mark.parametrize('shape',[(2,),(2,3),(2,3,4),(2,3,4,5),(2,2,3,4,5)])
@pytest.mark.parametrize('bit',[0,22,23,30,31])
def test_exact_flip(shape,bit):
    t=torch.ones(shape); original=t.clone(); y=flip(t,1,0,bit)
    a=t.view(torch.int32).reshape(-1); b=y.view(torch.int32).reshape(-1)
    mask=-(1<<31) if bit==31 else 1<<bit
    expected=a.clone(); expected[t.numel()//2]^=mask
    assert torch.equal(b,expected) and torch.equal(t,original)

def test_noncontiguous():
    t=torch.ones(2,3,4).transpose(1,2);y=flip(t,1,2,31)
    assert y[1].reshape(-1)[2]==-1 and torch.all(t==1)

@pytest.mark.parametrize('t',[torch.ones(2,3,dtype=torch.float16),torch.ones(2,3,dtype=torch.int32),torch.tensor(1.),torch.empty(0,2)])
def test_unsupported(t):
    with pytest.raises((ValueError,TypeError)): flip(t,0,0,1)

@pytest.mark.parametrize('coords',[(-1,0,0),(0,-1,0),(0,0,32),(2,0,0),(0,3,0)])
def test_invalid_coordinates(coords):
    with pytest.raises(IndexError): flip(torch.ones(2,3),*coords)

class Nested(nn.Module):
    def forward(self,x): return {'a':(x+0, x+1)}
class Shared(nn.Module):
    def __init__(self): super().__init__();self.shared=Nested()
    def forward(self,x): return self.shared(self.shared(x)['a'][0])['a'][0]

def test_repeated_nested_and_cleanup():
    m=Shared().eval();x=torch.ones(2,3); clean,s=run(m,(x,),modules=['shared'],capture=True)
    assert len(s)==4 and torch.equal(clean,x)
    f=Fault(Site('shared',1,('a',0)),1,0,31)
    y,_=run(m,(x,),modules=['shared'],fault=f)
    assert y[1,0]==-1 and torch.equal(y[0],x[0]) and not m.shared._forward_hooks
    assert Fault.from_record(json.loads(json.dumps(f.record())))==f
    with pytest.raises(ValueError): run(m,(x,),modules=['shared'],fault=Fault(Site('shared',4),0,0,0))
    assert not m.shared._forward_hooks

@pytest.mark.parametrize('name',['resnet18','mobilenet_v3_small','densenet121','mlp','lstm','gru','text_lstm','audio_cnn','audio_spectral_cnn','tiny_transformer','vit_tiny'])
def test_model_smoke(name):
    a=build(name,synthetic=True); x=torch.zeros((1,*a.shape),dtype=torch.long if a.modality=='text' else torch.float32)
    r=profile(a,[(0,x,0)],'test','synthetic',injections=2,recovery=True)
    assert len(r)==2 and all(z['recovered'] for z in r) and all(z['synthetic'] for z in r)
    assert all(set(DEPLOYABLE).issubset(z) for z in r)
    assert all(not m._forward_hooks for m in a.model.modules())

def test_checkpoint_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError): build('mlp')
    f=tmp_path/'ckpt.pt'; a=build('mlp',synthetic=True);torch.save(a.model.state_dict(),f)
    with pytest.raises(ValueError): build('mlp',checkpoint=f,expected_hash='bad')
    from src.v2.adapters import sha256
    b=build('mlp',checkpoint=f,expected_hash=sha256(f));assert b.checkpoint_hash==sha256(f) and not b.synthetic_only

def test_splits_and_risk():
    groups=np.repeat(np.arange(100),2); a,b,c,d=grouped_split(groups)
    assert all(not(set(groups[i])&set(groups[j])) for n,i in enumerate((a,b,c,d)) for j in (a,b,c,d)[n+1:])
    rng=np.random.default_rng(9);df=pd.DataFrame(rng.normal(size=(200,len(DEPLOYABLE))),columns=DEPLOYABLE);df['is_harmful']=np.tile([0,1],100);df['sampling_weight']=1.;df['group_id']=groups
    m=RiskModel().fit(df.iloc[a],df.iloc[b]);assert m.ready and np.isfinite(m.predict(df.iloc[d])).all()
    assert not set(m.columns)&set(ORACLE)
    with pytest.raises(ValueError): RiskModel().fit(df.iloc[a],df.iloc[a])
    assert calibrate_threshold([0,1],[.1,.9],.1)==-float('inf')
    assert empirical([0],[True])['residual_harm'] is None

def test_fault_sampling_reproducible():
    t=torch.ones(1,4); site=Site('x',0)
    assert sample_fault(site,t,random.Random(7),'exponent_enriched')==sample_fault(site,t,random.Random(7),'exponent_enriched')

def test_nonfinite_harm():
    assert harm(torch.tensor([[1.,0.]]),torch.tensor([[float('nan'),0.]]))['is_harmful']==1

def test_registered_adapter():
    from src.v2.adapters import register
    register('test_custom',lambda n:(nn.Sequential(nn.Linear(3,n)), 'tabular',(3,),('0',)))
    a=build('test_custom',synthetic=True);assert a.logits(a.model(torch.ones(1,3))).shape==(1,10)
    with pytest.raises(ValueError): register('test_custom',lambda n:None)

def test_transfer_disjoint():
    from src.v2.validation import heldout_model_split,clustered_interval,independent_campaign_split
    df=pd.DataFrame([(str(i),m,'a') for i in range(100) for m in ('resnet','mobile')],columns=['group_id','model_id','campaign_id'])
    a,b,c,d=heldout_model_split(df,'mobile')
    assert set(d.model_id)=={'mobile'} and all(set(x.model_id)=={'resnet'} for x in (a,b,c))
    assert all(not(set(x.group_id)&set(d.group_id)) for x in (a,b,c))
    assert clustered_interval(np.repeat(np.arange(30),2),lambda i:1.,n_boot=20)['lower']==1.
    with pytest.raises(ValueError): independent_campaign_split(df,'a','a')
    fresh=pd.DataFrame([('new','resnet','b')],columns=df.columns)
    _,test=independent_campaign_split(pd.concat([df,fresh]),'a','b'); assert len(test)==1

def test_feature_values_finite():
    a=features(torch.tensor([[1.,2.,0.,-3.]]),nn.Identity(),.5)
    assert all(np.isfinite(list(a.values()))) and a['zero_fraction']==.25

def test_npz_input(tmp_path):
    from src.v2.datasets import samples
    f=tmp_path/'input.npz';np.savez(f,x=np.zeros((3,16),np.float32),y=np.array([0,1,2]),ids=np.array(['a','b','c']))
    a=build('mlp',synthetic=True);assert [i for i,_,_ in samples(a,2,'.',42,False,1,f)]==['b','c']
    with pytest.raises(ValueError): list(samples(a,4,'.',42,False,0,f))

def test_resnet_reference_continuation():
    a=build('resnet18',synthetic=True);m=a.model;x=torch.randn(1,3,32,32)
    clean,s=run(m,(x,),modules=a.sites,capture=True);site=Site('layer2',0)
    f=Fault(site,0,10,31);out,_=run(m,(x,),modules=a.sites,fault=f)
    with torch.inference_mode():
        z=flip(s[site],0,10,31);reference=m.fc(m.avgpool(m.layer4(m.layer3(z))).flatten(1))
    assert torch.equal(out,reference)

def test_reference_recovery_returns_replay():
    from src.v2.recovery import verify_and_recover
    a=build('mlp',synthetic=True);x=torch.ones(1,16)
    with torch.inference_mode():clean=a.model(x)
    observed=clean+3
    out,did=verify_and_recover(a,x,observed,False);assert not did and torch.equal(out,observed)
    out,did=verify_and_recover(a,x,observed,True);assert did and torch.equal(out,clean)


def test_offline_sensitivity_matches_linear_response_and_preserves_fault_draws():
    from src.v2.adapters import Adapter
    from src.v2.sensitivity import SENSITIVITY, probe

    model = nn.Sequential(nn.Identity(), nn.Linear(1, 2, bias=False)).eval()
    with torch.no_grad():
        model[1].weight.copy_(torch.tensor([[3.0], [-1.0]]))
    adapter = Adapter('linear', model, 'tabular', (1,), 2, ('0',), None, True)
    x = torch.ones(1, 1)
    clean, snapshots = run(model, (x,), modules=adapter.sites, capture=True)
    site = Site('0', 0)
    result = probe(adapter, x, site, snapshots[site], clean, seed=8)
    assert result[SENSITIVITY[0]] == pytest.approx(5**.5, rel=1e-4)
    assert result[SENSITIVITY[1]] == pytest.approx(4, rel=1e-4)

    kwargs = dict(adapter=adapter, samples=[(0, x, 0)], campaign_id='test',
                  dataset_id='synthetic', injections=2)
    baseline = profile(**kwargs)
    augmented = profile(**kwargs, sensitivity=True)
    for before, after in zip(baseline, augmented):
        assert after['bit_pos'] == before['bit_pos']
        assert after['is_harmful'] == before['is_harmful']
        assert after[SENSITIVITY[0]] == pytest.approx(result[SENSITIVITY[0]], rel=1e-4)
    assert augmented[1]['probe_ms'] == 0
    assert not model[0]._forward_hooks


def test_independent_campaign_rejects_inputs_relabelled_under_new_groups():
    from src.v2.validation import independent_campaign_split

    frame = pd.DataFrame({
        'campaign_id': ['development', 'test', 'test'],
        'group_id': ['original', 'different', 'new'],
        'input_sha256': ['shared', 'shared', 'new'],
    })
    with pytest.raises(ValueError, match='share input content'):
        independent_campaign_split(frame, 'development', 'test')
    frame.loc[1, 'group_id'] = 'original'
    with pytest.raises(ValueError, match='share input groups'):
        independent_campaign_split(frame, 'development', 'test')


def test_cifar100_parquet_uses_fine_labels_and_its_own_normalization(tmp_path):
    import io
    from PIL import Image
    from src.v2.datasets import CIFAR_SPECS, samples

    image = io.BytesIO()
    Image.new('RGB', (32, 32)).save(image, format='PNG')
    pd.DataFrame({'img': [{'bytes': image.getvalue()}], 'fine_label': [99]}).to_parquet(
        tmp_path / 'cifar100_test.parquet',
    )
    adapter = build('resnet18', classes=100, synthetic=True)
    _, tensor, label = next(samples(adapter, 1, tmp_path, 42, False, dataset='cifar100'))
    _, _, mean, std, _ = CIFAR_SPECS['cifar100']
    assert label == 99
    torch.testing.assert_close(tensor[0, :, 0, 0], -torch.tensor(mean) / torch.tensor(std))


@pytest.mark.parametrize(('dtype', 'storage', 'sign_bit'), [
    (torch.float16, torch.int16, 15),
    (torch.bfloat16, torch.int16, 15),
    (torch.int8, torch.int8, 7),
])
@pytest.mark.parametrize('flip_sign', [False, True])
def test_opt_in_precision_hook_exact_xor(dtype, storage, sign_bit, flip_sign):
    model = nn.Sequential(nn.Identity()).eval()
    x = torch.ones(2, 2, dtype=dtype)
    site = Site('0', 0)
    bit = sign_bit if flip_sign else 0
    result, _ = run(model, (x,), fault=Fault(site, 1, 0, bit), dtype=dtype)
    expected = x.view(storage).clone()
    expected[1, 0] ^= -(1 << sign_bit) if flip_sign else 1
    assert torch.equal(result.view(storage), expected)
    assert torch.equal(x, torch.ones_like(x))
    _, snapshots = run(model, (x,), capture=True, dtype=dtype)
    assert torch.equal(snapshots[site], x)


def test_precision_fault_sampling_obeys_bit_width_and_int8_contract():
    site = Site('0', 0)
    t = torch.zeros(1, 8, dtype=torch.int8)
    rng = random.Random(7)
    fault, weight = sample_fault(site, t, rng, dtype=torch.int8)
    assert 0 <= fault.bit < 8 and weight == 1.0
    with pytest.raises(ValueError, match='uniform'):
        sample_fault(site, t, rng, 'exponent_enriched', dtype=torch.int8)
    with pytest.raises(IndexError):
        flip(t, 0, 0, 8, dtype=torch.int8)
    for dtype in (torch.float16, torch.bfloat16):
        fault, weight = sample_fault(site, torch.zeros(1, 3, dtype=dtype), rng,
                                     'exponent_enriched', dtype=dtype)
        assert 0 <= fault.bit < 16 and weight > 0


@pytest.mark.parametrize(('dtype', 'name'), [
    (torch.float16, 'float16'), (torch.bfloat16, 'bfloat16'),
])
def test_mixed_precision_campaign_faults_target_native_dtype(dtype, name):
    adapter = build('mlp', synthetic=True)
    sample = (0, torch.ones(1, 16), 0)
    rows = profile(adapter, [sample], 'precision', 'synthetic', injections=4,
                   activation_dtype=dtype, recovery=True)
    assert len(rows) == 4
    assert all(row['activation_dtype'] == name for row in rows)
    assert all(0 <= row['bit_pos'] < 16 and row['recovered'] for row in rows)


def test_deit_adapter_uses_canonical_imagenet_shape():
    pytest.importorskip('timm')
    adapter = build('deit_tiny_patch16_224', classes=1000, synthetic=True)
    assert adapter.shape == (3, 224, 224)
    result = profile(adapter, [(0, torch.zeros(1, *adapter.shape), 0)],
                     'deit', 'synthetic', injections=1, recovery=True)
    assert result[0]['recovered']
