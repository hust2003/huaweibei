"""Explicit MOSI metrics; zero-inclusive and zero-exclusive variants stay separate."""
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
from .metrics import compute_metrics


def mosi_metrics(true_class,pred_class,true_regression,pred_regression):
    result=compute_metrics(true_class,pred_class,true_regression,pred_regression)
    y=np.asarray(true_regression,dtype=float); p=np.asarray(pred_regression,dtype=float)
    nonzero=y!=0
    for suffix,mask in [('including_zero',np.ones(len(y),dtype=bool)),('excluding_zero',nonzero)]:
        yt=y[mask]>=0 if suffix=='including_zero' else y[mask]>0
        pt=p[mask]>=0 if suffix=='including_zero' else p[mask]>0
        result[f'acc2_{suffix}']=float(accuracy_score(yt,pt))
        result[f'weighted_f1_binary_{suffix}']=float(f1_score(yt,pt,average='weighted',zero_division=0))
    result['acc7']=float(np.mean(np.rint(np.clip(y,-3,3))==np.rint(np.clip(p,-3,3))))
    return result
