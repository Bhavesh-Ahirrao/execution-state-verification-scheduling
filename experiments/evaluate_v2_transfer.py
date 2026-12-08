"""Evaluate a held-out model from same-task records; never pool unlike datasets."""
import argparse,json
from pathlib import Path
import pandas as pd
from src.v2.validation import transfer

def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--target',required=True);p.add_argument('--dataset-id',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gamma',type=float,default=.1);args=p.parse_args()
    df=pd.read_csv(args.records);df=df[df.dataset_id==args.dataset_id]
    result=transfer(df,args.target,args.gamma)
    result['synthetic_only']=bool(df.synthetic.any())
    with args.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__': main()
