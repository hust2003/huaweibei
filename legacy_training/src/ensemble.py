from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import compute_metrics


def optimize_weights(pred_files,task='classification',trials=4000,seed=2026):
    dfs=[pd.read_csv(p) for p in pred_files]
    ids=dfs[0].id.astype(str).tolist()
    for d in dfs[1:]:
        if d.id.astype(str).tolist()!=ids: raise ValueError('prediction ids/order mismatch')
    rng=np.random.default_rng(seed); k=len(dfs); best=None
    candidates=[np.ones(k)/k]
    candidates += [np.eye(k)[i] for i in range(k)]
    candidates += [rng.dirichlet(np.ones(k)) for _ in range(trials)]
    ycls=dfs[0].true_class.to_numpy(int); yreg=dfs[0].true_regression.to_numpy(float)
    probs=np.stack([d[['p_negative','p_neutral','p_positive']].to_numpy(float) for d in dfs],0)
    regs=np.stack([d.pred_regression.to_numpy(float) for d in dfs],0)
    for w in candidates:
        if task=='classification':
            p=(probs*w[:,None,None]).sum(0); pred=p.argmax(1); m=compute_metrics(ycls,pred,yreg,(regs.mean(0))); score=m['macro_f1']+m['accuracy']
        else:
            r=(regs*w[:,None]).sum(0); pred=probs.mean(0).argmax(1); m=compute_metrics(ycls,pred,yreg,r); score=m['pearson']-m['mae']/3
        if best is None or score>best[0]: best=(score,w,m)
    return {'score':float(best[0]),'weights':best[1].tolist(),'metrics':best[2]}


def combine_prediction_frames(frames,cls_weights=None,reg_weights=None):
    k=len(frames); cls_weights=np.asarray(cls_weights if cls_weights is not None else np.ones(k)/k,float); reg_weights=np.asarray(reg_weights if reg_weights is not None else np.ones(k)/k,float)
    probs=np.stack([d[['p_negative','p_neutral','p_positive']].to_numpy(float) for d in frames],0)
    regs=np.stack([d.pred_regression.to_numpy(float) for d in frames],0)
    p=(probs*cls_weights[:,None,None]).sum(0); p=p/p.sum(1,keepdims=True); r=(regs*reg_weights[:,None]).sum(0)
    out=frames[0][['id']].copy(); out['pred_class']=p.argmax(1); out['pred_label']=out.pred_class.map({0:'Negative',1:'Neutral',2:'Positive'}); out['pred_regression']=r
    out['p_negative']=p[:,0]; out['p_neutral']=p[:,1]; out['p_positive']=p[:,2]
    return out

def fit_class_calibration(df):
    """Tune class-wise multiplicative probability biases on VALID only.
    Positive class is the reference scale 1.0; Negative/Neutral are searched.
    Objective matches the report metrics: Accuracy + Macro-F1.
    """
    from sklearn.metrics import accuracy_score,f1_score
    y=df.true_class.to_numpy(int); p=df[['p_negative','p_neutral','p_positive']].to_numpy(float)
    grid=np.linspace(.70,1.35,27); best=(-1e9,None)
    for bn in grid:
        for bu in grid:
            q=p*np.array([bn,bu,1.0])[None,:]; q=q/q.sum(1,keepdims=True); pred=q.argmax(1)
            score=float(accuracy_score(y,pred)+f1_score(y,pred,average='macro',zero_division=0))
            if score>best[0]: best=(score,[float(bn),float(bu),1.0])
    return {'score':best[0],'class_multipliers':best[1]}

def apply_class_calibration(df,cal):
    out=df.copy(); p=out[['p_negative','p_neutral','p_positive']].to_numpy(float); mul=np.asarray(cal.get('class_multipliers',[1,1,1]),float)
    p=p*mul[None,:]; p=p/np.maximum(p.sum(1,keepdims=True),1e-12)
    out[['p_negative','p_neutral','p_positive']]=p; out['pred_class']=p.argmax(1); out['pred_label']=pd.Series(out.pred_class,index=out.index).map({0:'Negative',1:'Neutral',2:'Positive'})
    return out

def fit_reg_calibration(df):
    """VALID-only affine calibration y'=clip(a*y+b,-3,3), optimized for Pearson - MAE/3."""
    from .metrics import compute_metrics
    y=df.true_regression.to_numpy(float); r=df.pred_regression.to_numpy(float); dummy=np.zeros(len(y),int)
    best=(-1e9,1.0,0.0,None)
    for a in np.linspace(.75,1.25,101):
        b=float(np.median(y-a*r)); q=np.clip(a*r+b,-3,3); m=compute_metrics(dummy,dummy,y,q); score=m['pearson']-m['mae']/3
        if score>best[0]: best=(float(score),float(a),b,m)
    return {'score':best[0],'scale':best[1],'bias':best[2],'metrics':best[3]}

def apply_reg_calibration(df,cal):
    out=df.copy(); out['pred_regression']=np.clip(float(cal.get('scale',1.0))*out.pred_regression.to_numpy(float)+float(cal.get('bias',0.0)),-3,3); return out
