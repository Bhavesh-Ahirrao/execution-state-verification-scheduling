"""Run from repository root: python -m experiments.run_v2 --help"""
import argparse, hashlib, json, platform, subprocess, sys
from pathlib import Path
import pandas as pd
import torch
from src.v2.adapters import REGISTRY, build, sha256
from src.v2.campaign import ACTIVATION_DTYPES, inference_precision, profile
from src.v2.datasets import samples, CIFAR_SPECS
from src.v2.sensitivity import SENSITIVITY
from src.v2.risk import RiskModel, grouped_split, evaluate, calibrate_threshold, empirical


def analyse(df,gamma,seed):
    result={}
    if df.group_id.nunique()<12: return {'status':'insufficient_groups'}
    a,b,c,d=grouped_split(df.group_id,seed)
    train,cal,val,test=[df.iloc[i] for i in (a,b,c,d)]
    result['split_counts']={k:{'rows':len(v),'harms':int(v.is_harmful.sum())} for k,v in zip(('train','calibration','validation','test'),(train,cal,val,test))}
    tiers = ['static', 'state', 'pre_injection', 'offline_oracle', 'offline_all']
    if set(SENSITIVITY).issubset(df.columns):
        tiers.append('offline_sensitivity')
    for tier in tiers:
        for kind in ('logistic','boosting','forest'):
            m=RiskModel(tier,kind).fit(train,cal)
            key=f'{tier}:{kind}'
            if not m.ready:
                result[key]={'status':'insufficient_calibration_events','fallback':empirical(test.is_harmful,[True]*len(test),test.sampling_weight)}; continue
            pv=m.predict(val); pt=m.predict(test)
            # Cost weights only use measured clean/replay runtime, not fault labels.
            # Reference replay time is an offline measured cost; otherwise use clean capture proxy.
            cost_col='replay_ms' if val.replay_ms.notna().all() and test.replay_ms.notna().all() else 'clean_ms'
            cv=val[cost_col].clip(lower=.001).to_numpy(); ct=test[cost_col].clip(lower=.001).to_numpy()
            threshold=calibrate_threshold(val.is_harmful,pv,gamma,val.sampling_weight,cv)
            result[key]={'status':'evaluated','metrics':evaluate(test.is_harmful,pt,test.sampling_weight),'threshold':threshold if abs(threshold)!=float('inf') else None,'fallback_verify_all':threshold==-float('inf'),'policy':empirical(test.is_harmful,pt/ct>=threshold,test.sampling_weight,ct),'offline_oracle':tier.startswith('offline'),'cost_measure':cost_col,'timing_assumption':'offline timing, not deployable online cost prediction'}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',choices=REGISTRY,required=True);p.add_argument('--synthetic',action='store_true');p.add_argument('--checkpoints',type=Path,help='JSON mapping model -> path, sha256');p.add_argument('--data-dir',default='./data');p.add_argument('--npz',type=Path,help='Preprocessed arrays x,y, optional stable ids');p.add_argument('--dataset-id',help='Required with NPZ; must identify data and preprocessing');p.add_argument('--preprocessing',help='Required with NPZ; must match checkpoint manifest');p.add_argument('--sample-offset',type=int,default=0);p.add_argument('--classes',type=int);p.add_argument('--samples',type=int,default=20);p.add_argument('--injections',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--input-seed',type=int,default=42);p.add_argument('--campaign-id',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--gamma',type=float,default=.1);p.add_argument('--recovery',action='store_true');p.add_argument('--threads',type=int,default=1);
    p.add_argument('--dataset', choices=CIFAR_SPECS, help='Built-in real dataset (default: cifar10)')
    p.add_argument('--activation-dtype', choices=ACTIVATION_DTYPES, default='float32',
                   help='Autocast precision and observed fault tensor dtype')
    p.add_argument('--sensitivity', action='store_true', help='Measure offline downstream sensitivity with two extra forwards per sampled site')
    p.add_argument('--min-clean-accuracy', type=float, help='Reject a real campaign if any model falls below this fraction on its clean inputs')
    args=p.parse_args()
    activation_dtype = ACTIVATION_DTYPES[args.activation_dtype]
    if args.sensitivity and activation_dtype != torch.float32:
        p.error('--sensitivity currently requires float32')
    if args.samples<1 or args.injections<1 or len(set(args.models))!=len(args.models): p.error('Positive counts and unique models required')
    if not 0<=args.gamma<=1: p.error('gamma must be in [0,1]')
    if args.min_clean_accuracy is not None and (args.synthetic or not 0 <= args.min_clean_accuracy <= 1):
        p.error('Clean accuracy gate requires a real campaign and a fraction in [0,1]')
    if not args.synthetic and not args.checkpoints: p.error('Real campaigns require checkpoint manifest')
    if args.npz and (args.synthetic or not args.dataset_id or not args.preprocessing): p.error('NPZ requires real mode, dataset-id and preprocessing contract')
    if args.dataset and (args.synthetic or args.npz):
        p.error('--dataset selects built-in CIFAR; omit it for synthetic and NPZ campaigns')
    dataset = args.dataset or 'cifar10'
    classes, preprocessing, *_ = CIFAR_SPECS[dataset]
    if args.classes is None:
        args.classes = classes
    if not args.synthetic and not args.npz and args.classes != classes:
        p.error(f'{dataset} requires {classes} classes')
    if args.sample_offset<0 or args.classes<2: p.error('Invalid offset or class count')
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(args.seed)
    checkpoints=json.loads(args.checkpoints.read_text()) if args.checkpoints else {}
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except Exception: commit=None
    source_paths = [*Path('src/v2').glob('*.py'), Path(__file__)]
    source_hashes = {str(path): sha256(path) for path in source_paths}
    args.output.mkdir(parents=True,exist_ok=False)
    allrows=[]; metadata=[]
    for name in args.models:
        torch.manual_seed(args.input_seed)
        cp=checkpoints.get(name,{})
        expected_preprocessing=args.preprocessing if args.npz else preprocessing
        if not args.synthetic and cp.get('preprocessing')!=expected_preprocessing: raise ValueError('Checkpoint preprocessing mismatch')
        model=build(name,classes=args.classes,checkpoint=cp.get('path'),expected_hash=cp.get('sha256'),device=args.device,synthetic=args.synthetic)
        did=f'synthetic:{model.modality}:{model.shape}:seed{args.input_seed}' if args.synthetic else (args.dataset_id if args.npz else f'{dataset}:test')
        inputs = samples(model,args.samples,args.data_dir,args.input_seed,args.synthetic,args.sample_offset,args.npz,dataset=dataset)
        if args.min_clean_accuracy is not None:
            inputs = list(inputs)
            with torch.inference_mode(), inference_precision(args.device, activation_dtype):
                correct = sum(int(model.logits(model.model(x.to(args.device))).argmax()) == label
                              for _, x, label in inputs)
            accuracy = correct / len(inputs)
            if accuracy < args.min_clean_accuracy:
                raise ValueError(f'{name} clean accuracy {accuracy:.3f} below gate {args.min_clean_accuracy:.3f}')
        rows=profile(model,inputs,args.campaign_id,did,args.seed,args.injections,recovery=args.recovery, sensitivity=args.sensitivity, activation_dtype=activation_dtype)
        allrows.extend(rows); metadata.append(dict(model=name,checkpoint_hash=model.checkpoint_hash,modality=model.modality,shape=model.shape,rows=len(rows),harms=sum(r['is_harmful'] for r in rows),clean_accuracy=None if args.synthetic else sum(r['clean_prediction']==r['label'] for r in rows)/len(rows)))
    df=pd.DataFrame(allrows); df.to_csv(args.output/'records.csv',index=False)
    # Train/evaluate separately per dataset: modality mixing changes the target population.
    summary={k:analyse(g,args.gamma,args.seed) for k,g in df.groupby('dataset_id')}
    parquet = Path(args.data_dir) / f'{dataset}_test.parquet'
    data_file = args.npz or (parquet if not args.synthetic and parquet.is_file() else None)
    manifest=dict(dataset_file_sha256=sha256(data_file) if data_file else None,campaign_id=args.campaign_id,git_commit=commit,torch=torch.__version__,python=sys.version,platform=platform.platform(),device=args.device,synthetic=args.synthetic,seed=args.seed,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},models=metadata,npz_sha256=sha256(args.npz) if args.npz else None,records_sha256=sha256(args.output/'records.csv'),source_sha256=source_hashes,assumptions=f'Single transient {args.activation_dtype} logical activation fault; uniform selected site and element, exponent-enriched bit sampling; trusted replay; empirical harm only. Synthetic campaigns are engineering tests, not research evidence.')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False));(args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(metadata,indent=2))
if __name__=='__main__': main()
