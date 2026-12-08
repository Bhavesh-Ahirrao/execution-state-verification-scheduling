"""Locked development campaign vs independent, disjoint-input test campaign."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.v2.sensitivity import SENSITIVITY
from src.v2.risk import RiskModel,grouped_split,calibrate_threshold,empirical,evaluate
from src.v2.validation import independent_campaign_split,clustered_interval,transfer

def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--train-campaign',required=True);p.add_argument('--test-campaign',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gamma',type=float,default=.1);
    p.add_argument('--dataset-transfer', action='store_true', help='Exploratory zero-shot test on a different real dataset')
    a=p.parse_args()
    df=pd.read_csv(a.records)
    if not a.dataset_transfer and df.dataset_id.nunique()!=1:
        raise ValueError('One dataset per external comparison')
    development,test=independent_campaign_split(df,a.train_campaign,a.test_campaign)
    source_datasets = development.dataset_id.unique()
    target_datasets = test.dataset_id.unique()
    if len(source_datasets) != 1 or len(target_datasets) != 1:
        raise ValueError('Each campaign must use exactly one dataset')
    if a.dataset_transfer:
        if source_datasets[0] == target_datasets[0] or development.synthetic.any() or test.synthetic.any():
            raise ValueError('Dataset transfer requires two distinct real datasets')
    tr,ca,va,_=grouped_split(development.group_id,42);train,cal,val=[development.iloc[i] for i in (tr,ca,va)]
    y=test.is_harmful.to_numpy(int);w=test.sampling_weight.to_numpy(float);rng=np.random.default_rng(42)
    summary={'development_campaign':a.train_campaign,'test_campaign':a.test_campaign,'test_groups':int(test.group_id.nunique()),'test_rows':len(test),'harm_events':int(y.sum()),'target_gamma':a.gamma,'synthetic':bool(df.synthetic.any()),'scores':{},'baselines':{},'transfer_development':{},'notes':'Weighted estimates under defined sampling design; no guarantee. Bootstrap intervals describe observed clusters and can be degenerate at zero misses. No selection on test.'}
    summary['development_dataset'] = str(source_datasets[0])
    summary['test_dataset'] = str(target_datasets[0])
    summary['dataset_transfer'] = a.dataset_transfer
    if a.dataset_transfer:
        summary['notes'] += ' Exploratory zero-shot transfer; domain, model and modality shifts may coincide.'
    tiers = ['static', 'state', 'pre_injection', 'offline_oracle', 'offline_all']
    if set(SENSITIVITY).issubset(df.columns) and all(
        frame.loc[:, list(SENSITIVITY)].notna().all().all() for frame in (development, test)
    ):
        tiers.append('offline_sensitivity')
    for t in tiers:
        for k in ('logistic','boosting','forest'):
            m=RiskModel(t,k).fit(train,cal);key=t+':'+k
            if not m.ready: summary['scores'][key]={'status':'insufficient_calibration_events','policy':empirical(y,np.ones(len(y),bool),w)};continue
            pv=m.predict(val);pt=m.predict(test);threshold=calibrate_threshold(val.is_harmful,pv,a.gamma,val.sampling_weight)
            v=pt>=threshold
            summary['scores'][key]={'metrics':evaluate(y,pt,w),'policy':empirical(y,v,w),'cluster_ci':clustered_interval(test.group_id,lambda ix: empirical(y[ix],v[ix],w[ix])['residual_harm'],n_boot=200),'fallback_verify_all':threshold==-float('inf')}
    summary['baselines']['always_verify']=empirical(y,np.ones(len(y),bool),w)
    summary['baselines']['uniform_random']=empirical(y,rng.random(len(y))>=a.gamma,w)
    if development.model_id.nunique() > 1:
        for model in sorted(development.model_id.unique()):
            summary['transfer_development'][model] = transfer(development, model, a.gamma, n_boot=100)
    with a.output.open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
