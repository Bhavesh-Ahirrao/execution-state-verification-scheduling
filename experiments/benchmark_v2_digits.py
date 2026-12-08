"""Real local sklearn digits engineering benchmark, independent of CIFAR evidence.
Train two lightweight architectures on disjoint training data; campaign on test only.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from src.v2.adapters import register,build,sha256
from src.v2.campaign import profile
from src.v2.validation import transfer,independent_campaign_split
from experiments.run_v2 import analyse

def digit_mlp(n):
    return nn.Sequential(nn.Flatten(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,n)),'image',(1,8,8),('1','2')
def digit_cnn(n):
    return nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(256,n)),'image',(1,8,8),('0','3','4')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=150);p.add_argument('--injections',type=int,default=8);p.add_argument('--epochs',type=int,default=20);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    raw=load_digits();x=torch.tensor(raw.images[:,None,:,:]/16,dtype=torch.float32);y=torch.tensor(raw.target,dtype=torch.long)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=42,stratify=y.numpy())
    if not 1<=a.samples<=len(te)//2: raise ValueError('Need two disjoint equally sized test campaigns')
    register('digits_mlp',digit_mlp);register('digits_cnn',digit_cnn);metadata=[];rows=[]
    for name in ('digits_mlp','digits_cnn'):
        torch.manual_seed(42);adapter=build(name,synthetic=True);m=adapter.model;opt=torch.optim.Adam(m.parameters(),lr=.003);gen=torch.Generator().manual_seed(42)
        for epoch in range(a.epochs):
            m.train()
            for idx in torch.tensor(tr)[torch.randperm(len(tr),generator=gen)].split(64):
                opt.zero_grad();loss=nn.functional.cross_entropy(m(x[idx]),y[idx]);loss.backward();opt.step()
        checkpoint=a.output/(name+'.pt');torch.save(m.state_dict(),checkpoint);digest=sha256(checkpoint);adapter=build(name,checkpoint=checkpoint,expected_hash=digest)
        with torch.inference_mode(): acc=float((adapter.model(x[te]).argmax(1)==y[te]).float().mean())
        metadata.append(dict(model=name,test_accuracy=acc,checkpoint_sha256=digest,epochs=a.epochs,training_examples=len(tr),heldout_examples=len(te)))
        for c,ids,seed in [('DIGITS-PILOT-A',te[:a.samples],101),('DIGITS-PILOT-B',te[a.samples:2*a.samples],202)]:
            rows.extend(profile(adapter,((int(i),x[i:i+1],int(y[i])) for i in ids),c,'sklearn_digits:v1:test',seed,a.injections,recovery=True))
        print(metadata[-1],flush=True)
    df=pd.DataFrame(rows);df.to_csv(a.output/'records.csv',index=False)
    src,tgt=independent_campaign_split(df,'DIGITS-PILOT-A','DIGITS-PILOT-B'); assert not set(src.group_id)&set(tgt.group_id)
    summary={'classification_baselines':metadata,'campaigns':{k:{'rows':len(v),'harms':int(v.is_harmful.sum()),'input_groups':int(v.group_id.nunique()),'replay_matches':int(v.recovered.sum())} for k,v in df.groupby('campaign_id')},'within_campaign_A':analyse(src,.1,42),'transfer_A':transfer(src,'digits_cnn',n_boot=100),'limitations':'Small engineering pilot on sklearn digits, not CIFAR-10 or production hardware. No claims of generalization or safety. Campaign B reserved; no tuning on B.'}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));(a.output/'split.json').write_text(json.dumps({'train':tr.tolist(),'test':te.tolist(),'campaign_A':te[:a.samples].tolist(),'campaign_B':te[a.samples:2*a.samples].tolist()}));(a.output/'manifest.json').write_text(json.dumps({'torch':torch.__version__,'python':sys.version,'dataset':'sklearn digits','input_preprocessing':'pixel/16','fault_seeds':[101,202],'training_seed':42,'records_sha256':sha256(a.output/'records.csv'),'split_sha256':sha256(a.output/'split.json'),'source_sha256':{str(p):sha256(p) for p in [*Path('src/v2').glob('*.py'),Path(__file__)]}},indent=2))
if __name__=='__main__':main()
