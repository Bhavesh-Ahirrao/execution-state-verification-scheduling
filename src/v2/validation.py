"""Held-out model/campaign evaluation and grouped uncertainty estimates."""
import numpy as np
from .sensitivity import SENSITIVITY
from .risk import RiskModel, grouped_split, evaluate, empirical, calibrate_threshold


def heldout_model_split(df, target,seed=42):
    """All inputs in held-out test groups are excluded from other-model training.

    Zero-shot calibration and threshold selection use source models only.
    """
    if target not in set(df.model_id) or df.model_id.nunique()<2: raise ValueError('Need target and at least one source architecture')
    a,b,c,d=grouped_split(df.group_id,seed)
    source=[df.iloc[i].loc[lambda x:x.model_id!=target] for i in (a,b,c)]
    test=df.iloc[d].loc[lambda x:x.model_id==target]
    if any(x.empty for x in (*source,test)): raise ValueError('Empty source or target split')
    return (*source,test)


def clustered_interval(groups,statistic,seed=42,n_boot=1000):
    """Percentile bootstrap, resampling input clusters (not individual injections)."""
    groups=np.asarray(groups); unique=np.unique(groups)
    if len(unique)<2: return None
    by=[np.flatnonzero(groups==g) for g in unique]; rng=np.random.default_rng(seed); vals=[]
    for _ in range(n_boot):
        ix=np.concatenate([by[j] for j in rng.integers(0,len(by),len(by))]); v=statistic(ix)
        if v is not None and np.isfinite(v): vals.append(float(v))
    if len(vals)<max(10,n_boot*.8): return None
    return dict(lower=float(np.quantile(vals,.025)),upper=float(np.quantile(vals,.975)),valid=len(vals),requested=n_boot)


def transfer(df,target,gamma=.1,seed=42,n_boot=200):
    train,cal,val,test=heldout_model_split(df,target,seed)
    y=test.is_harmful.to_numpy(int); w=test.sampling_weight.to_numpy(float); result={}
    tiers = ['static', 'pre_injection', 'offline_oracle', 'offline_all']
    if set(SENSITIVITY).issubset(df.columns) and df.loc[:, list(SENSITIVITY)].notna().all().all():
        tiers.append('offline_sensitivity')
    for tier in tiers:
        m=RiskModel(tier).fit(train,cal)
        if not m.ready:
            result[tier]={'status':'insufficient_calibration_events','policy':empirical(y,np.ones(len(y),bool),w)}; continue
        pv=m.predict(val); pt=m.predict(test)
        threshold=calibrate_threshold(val.is_harmful,pv,gamma,val.sampling_weight)
        verified=pt>=threshold
        metrics=evaluate(y,pt,w); policy=empirical(y,verified,w)
        ci=clustered_interval(test.group_id,lambda i: empirical(y[i],verified[i],w[i])['residual_harm'],seed,n_boot)
        result[tier]={'status':'evaluated','metrics':metrics,'policy':policy,'residual_harm_cluster_ci':ci,'fallback_verify_all':threshold==-float('inf')}
    return {'target':target,'source_models':sorted(set(train.model_id)),'test_groups':int(test.group_id.nunique()),'zero_shot':True,'results':result}


def independent_campaign_split(df, train_campaign, test_campaign):
    """Require separate campaign IDs and disjoint stable inputs."""
    if train_campaign == test_campaign:
        raise ValueError('Campaign IDs must differ')
    train = df.loc[df.campaign_id == train_campaign]
    test = df.loc[df.campaign_id == test_campaign]
    if train.empty or test.empty:
        raise ValueError('Both campaigns must have records')
    if set(train.group_id) & set(test.group_id):
        raise ValueError('Campaigns share input groups')
    if 'input_sha256' in df and set(train.input_sha256) & set(test.input_sha256):
        raise ValueError('Campaigns share input content under different group IDs')
    return train, test
