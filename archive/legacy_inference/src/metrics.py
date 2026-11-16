from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from scipy.stats import pearsonr

def compute_metrics(y_cls,p_cls,y_reg,p_reg):
    y_cls=np.asarray(y_cls,int); p_cls=np.asarray(p_cls,int); y_reg=np.asarray(y_reg,float); p_reg=np.asarray(p_reg,float)
    mae=float(np.mean(np.abs(y_reg-p_reg))) if len(y_reg) else float('nan')
    corr=float(pearsonr(y_reg,p_reg).statistic) if len(y_reg)>1 and np.std(y_reg)>0 and np.std(p_reg)>0 else 0.0
    return {'accuracy':float(accuracy_score(y_cls,p_cls)), 'macro_f1':float(f1_score(y_cls,p_cls,average='macro',zero_division=0)),
            'weighted_f1':float(f1_score(y_cls,p_cls,average='weighted',zero_division=0)), 'mae':mae, 'pearson':corr}

def joint_score(m): return m['accuracy']+m['macro_f1']+m['pearson']-m['mae']/3.0
