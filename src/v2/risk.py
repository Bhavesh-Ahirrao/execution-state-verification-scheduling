"""Group-separated ranking, calibration, and empirical scheduling.

No finite-sample guarantee under shift. No post-fault features accepted.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from .features import STATIC,STATE,ORACLE
from .sensitivity import SENSITIVITY

TIERS={'static':STATIC,'state':STATE,'pre_injection':STATIC+STATE,'offline_oracle':STATIC+ORACLE,'offline_all':STATIC+ORACLE+STATE,
       'offline_sensitivity':STATIC+STATE+SENSITIVITY}

def grouped_split(groups,seed=42):
    groups=np.asarray(groups); ids=np.unique(groups)
    if len(ids)<12: raise ValueError('At least 12 distinct groups required')
    ids=np.random.default_rng(seed).permutation(ids); n=len(ids)
    cuts=[int(n*.5),int(n*.65),int(n*.8)]
    return tuple(np.flatnonzero(np.isin(groups,x)) for x in np.split(ids,cuts))

class RiskModel:
    def __init__(self,tier='pre_injection',kind='logistic'):
        if tier not in TIERS: raise ValueError('Unknown feature tier')
        self.columns=TIERS[tier]; self.tier=tier
        models={'logistic':lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)), 'boosting':lambda:HistGradientBoostingClassifier(max_iter=100,random_state=42), 'forest':lambda:RandomForestClassifier(n_estimators=100,min_samples_leaf=5,random_state=42,n_jobs=1)}
        if kind not in models: raise ValueError('Unknown risk estimator')
        self.model=models[kind](); self.kind=kind; self.cal=None; self.ready=False
    def matrix(self,df):
        x=df.loc[:,list(self.columns)].to_numpy(float)
        if not np.isfinite(x).all(): raise ValueError('Nonfinite features')
        return x
    def fit(self,train,calibration,weight_col='sampling_weight',min_per_class=10):
        self.ready=False; self.cal=None
        if set(train.group_id)&set(calibration.group_id): raise ValueError('Train/calibration leakage')
        yt=train.is_harmful.to_numpy(int); yc=calibration.is_harmful.to_numpy(int)
        if min(np.sum(yc==0),np.sum(yc==1))<min_per_class or len(np.unique(yt))<2:
            return self
        wt=train[weight_col].to_numpy(float); wc=calibration[weight_col].to_numpy(float)
        if not(np.isfinite(wt).all() and np.isfinite(wc).all() and (wt>0).all() and (wc>0).all()): raise ValueError('Invalid sampling weights')
        if self.kind=='logistic': self.model.fit(self.matrix(train),yt,logisticregression__sample_weight=wt)
        else: self.model.fit(self.matrix(train),yt,sample_weight=wt)
        self.cal=LogisticRegression(max_iter=1000)
        self.cal.fit(self._raw(calibration).reshape(-1,1),yc,sample_weight=wc)
        self.ready=True; return self
    def _raw(self,df):
        p=self.model.predict_proba(self.matrix(df))[:,1].clip(1e-7,1-1e-7)
        return np.log(p/(1-p))
    def predict(self,df):
        if not self.ready: raise RuntimeError('Insufficient calibration events; use fallback')
        return self.cal.predict_proba(self._raw(df).reshape(-1,1))[:,1]


def empirical(y,verify,weights=None,costs=None):
    y=np.asarray(y,int); v=np.asarray(verify,bool); w=np.ones(len(y)) if weights is None else np.asarray(weights,float); c=np.ones(len(y)) if costs is None else np.asarray(costs,float)
    if not(len(y)==len(v)==len(w)==len(c)) or not len(y) or not np.isfinite(w).all() or not np.isfinite(c).all() or (w<=0).any() or (c<=0).any(): raise ValueError('Invalid policy arrays')
    denom=np.sum(w*y)
    return {'residual_harm':float(np.sum(w*y*(~v))/denom) if denom else None,'harm_events':int(y.sum()),'missed_harms':int(np.sum(y*(~v))),'verification_rate':float(v.mean()),'weighted_cost_fraction':float(np.sum(w*c*v)/np.sum(w*c))}


def calibrate_threshold(y,risk,gamma,weights=None,costs=None,min_harms=20):
    """Validation-only greedy threshold on risk/cost; insufficient events => verify all."""
    y=np.asarray(y,int); p=np.asarray(risk,float); c=np.ones(len(y)) if costs is None else np.asarray(costs,float)
    if not 0<=gamma<=1 or len(p)!=len(y) or len(c)!=len(y) or not np.isfinite(p).all() or not np.isfinite(c).all() or (c<=0).any(): raise ValueError('Invalid policy calibration')
    if y.sum()<min_harms: return -float('inf')
    score=p/c; best=-float('inf')
    for threshold in np.r_[np.unique(score),float('inf')]:
        r=empirical(y,score>=threshold,weights,c)['residual_harm']
        if r is not None and r<=gamma: best=float(threshold)
        else: break
    return best


def evaluate(y,p,w=None):
    y=np.asarray(y); p=np.asarray(p); w=None if w is None else np.asarray(w)
    return {'auroc':float(roc_auc_score(y,p,sample_weight=w)) if len(np.unique(y))==2 else None,'auprc':float(average_precision_score(y,p,sample_weight=w)) if len(np.unique(y))==2 else None,'brier':float(brier_score_loss(y,p,sample_weight=w))}
