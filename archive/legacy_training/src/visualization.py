from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def _save(fig,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(path,dpi=220,bbox_inches='tight'); plt.close(fig)

def plot_history(history_json,outdir):
    import json
    h=json.load(open(history_json,encoding='utf-8'))['history']; d=pd.DataFrame(h); outdir=Path(outdir)
    fig,ax=plt.subplots(figsize=(8,4.8)); ax.plot(d.epoch,d.train_loss,marker='o'); ax.set(xlabel='Epoch',ylabel='Training loss',title='Training loss curve'); ax.grid(alpha=.25); _save(fig,outdir/'training_loss.png')
    fig,ax=plt.subplots(figsize=(8,4.8));
    for c in ['accuracy','macro_f1','pearson']:
        if c in d: ax.plot(d.epoch,d[c],marker='o',label=c)
    ax.set(xlabel='Epoch',ylabel='Score',title='Validation classification/correlation'); ax.legend(); ax.grid(alpha=.25); _save(fig,outdir/'validation_scores.png')
    fig,ax=plt.subplots(figsize=(8,4.8)); ax.plot(d.epoch,d.mae,marker='o'); ax.set(xlabel='Epoch',ylabel='MAE',title='Validation MAE'); ax.grid(alpha=.25); _save(fig,outdir/'validation_mae.png')

def plot_validation_predictions(csv_path,outdir,prefix='validation'):
    d=pd.read_csv(csv_path); outdir=Path(outdir)
    if 'true_class' in d:
        cm=confusion_matrix(d.true_class,d.pred_class,labels=[0,1,2]); fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap='Blues');
        ax.set_xticks(range(3),['Negative','Neutral','Positive']); ax.set_yticks(range(3),['Negative','Neutral','Positive']); ax.set(xlabel='Predicted',ylabel='True',title='Confusion matrix')
        for i in range(3):
            for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
        fig.colorbar(im,ax=ax); _save(fig,outdir/f'{prefix}_confusion_matrix.png')
    if 'true_regression' in d:
        fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(d.true_regression,d.pred_regression,s=14,alpha=.55); ax.plot([-3,3],[-3,3],'--'); ax.set(xlim=(-3.1,3.1),ylim=(-3.1,3.1),xlabel='True intensity',ylabel='Predicted intensity',title='Regression: predicted vs true'); ax.grid(alpha=.2); _save(fig,outdir/f'{prefix}_regression_scatter.png')
        res=d.pred_regression-d.true_regression; fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(res,bins=30); ax.axvline(0,linestyle='--'); ax.set(xlabel='Prediction error',ylabel='Count',title='Regression residual distribution'); _save(fig,outdir/f'{prefix}_residual_hist.png')
        # Regression error by true-intensity region.
        bins=np.linspace(-3,3,13); centers=(bins[:-1]+bins[1:])/2; b=np.digitize(d.true_regression,bins)-1; maes=[]; ns=[]
        for j in range(len(centers)):
            q=(b==j); maes.append(np.mean(np.abs(res[q])) if q.any() else np.nan); ns.append(int(q.sum()))
        fig,ax=plt.subplots(figsize=(9,4.8)); ax.bar(centers,np.nan_to_num(maes,nan=0),width=.42); ax.set(xlabel='True sentiment intensity bin',ylabel='MAE',title='Regression error across sentiment intensity'); ax.grid(axis='y',alpha=.2); _save(fig,outdir/f'{prefix}_mae_by_intensity.png')
    if {'true_class','pred_class','p_negative','p_neutral','p_positive'}.issubset(d.columns):
        from sklearn.metrics import precision_recall_fscore_support
        pr,rc,f1,sup=precision_recall_fscore_support(d.true_class,d.pred_class,labels=[0,1,2],zero_division=0)
        xx=np.arange(3); fig,ax=plt.subplots(figsize=(8,4.8)); w=.25; ax.bar(xx-w,pr,w,label='Precision'); ax.bar(xx,rc,w,label='Recall'); ax.bar(xx+w,f1,w,label='F1'); ax.set_xticks(xx,['Negative','Neutral','Positive']); ax.set_ylim(0,1); ax.set(title='Per-class classification performance',ylabel='Score'); ax.legend(); _save(fig,outdir/f'{prefix}_per_class_metrics.png')
        probs=d[['p_negative','p_neutral','p_positive']].to_numpy(float); conf=probs.max(1); correct=(d.pred_class.to_numpy()==d.true_class.to_numpy())
        fig,ax=plt.subplots(figsize=(8,4.8)); ax.hist(conf[correct],bins=np.linspace(0,1,21),alpha=.65,label='Correct'); ax.hist(conf[~correct],bins=np.linspace(0,1,21),alpha=.65,label='Incorrect'); ax.set(xlabel='Maximum predicted probability',ylabel='Samples',title='Prediction confidence distribution'); ax.legend(); _save(fig,outdir/f'{prefix}_confidence_hist.png')
        edges=np.linspace(0,1,11); xs=[]; ys=[]; cnt=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            q=(conf>=lo)&(conf<(hi if hi<1 else hi+1e-9));
            if q.any(): xs.append(float(conf[q].mean())); ys.append(float(correct[q].mean())); cnt.append(int(q.sum()))
        fig,ax=plt.subplots(figsize=(5.5,5)); ax.plot([0,1],[0,1],'--'); ax.plot(xs,ys,marker='o'); ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean confidence',ylabel='Empirical accuracy',title='Reliability diagram'); ax.grid(alpha=.2); _save(fig,outdir/f'{prefix}_reliability_diagram.png')

def plot_missingness(csv_path,outdir):
    d=pd.read_csv(csv_path); outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    clean=d[d.pattern=='NONE'].iloc[0] if (d.pattern=='NONE').any() else None
    # Keep the required type × rate × position analysis on controlled one-block scenarios.
    if 'scenario' in d.columns:
        core=d[(d.pattern!='NONE') & (d.scenario=='single_block')].copy()
        multi=d[(d.pattern!='NONE') & (d.scenario=='multi_block')].copy()
    else:
        core=d[d.pattern!='NONE'].copy(); multi=pd.DataFrame()
    for metric in ['accuracy','macro_f1','mae','pearson']:
        fig,ax=plt.subplots(figsize=(9,5.2))
        q=core[core.position=='random'] if 'position' in core else core
        for pat,g in q.groupby('pattern'):
            g=g.sort_values('rate'); ax.plot(g.rate,g[metric],marker='o',label=pat)
        if clean is not None: ax.axhline(float(clean[metric]),linestyle='--',linewidth=1.2,label='Clean baseline')
        ax.set(xlabel='Missing rate',ylabel=metric,title=f'{metric} vs missing rate (single local block)'); ax.legend(ncol=4); ax.grid(alpha=.25); _save(fig,outdir/f'missing_rate_{metric}.png')
        piv=q.pivot_table(index='pattern',columns='rate',values=metric,aggfunc='mean')
        if len(piv):
            fig,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(piv.to_numpy(),aspect='auto'); ax.set_yticks(range(len(piv.index)),piv.index); ax.set_xticks(range(len(piv.columns)),[f'{x:.0%}' for x in piv.columns]); ax.set(xlabel='Missing rate',ylabel='Pattern',title=f'{metric} heatmap (single local block)'); fig.colorbar(im,ax=ax); _save(fig,outdir/f'missing_heatmap_{metric}.png')
            if clean is not None:
                if metric=='mae': deg=piv-float(clean[metric])
                else: deg=float(clean[metric])-piv
                fig,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(deg.to_numpy(),aspect='auto'); ax.set_yticks(range(len(deg.index)),deg.index); ax.set_xticks(range(len(deg.columns)),[f'{x:.0%}' for x in deg.columns]); ax.set(xlabel='Missing rate',ylabel='Pattern',title=f'{metric} degradation from clean'); fig.colorbar(im,ax=ax); _save(fig,outdir/f'missing_degradation_{metric}.png')
        if len(multi):
            fig,ax=plt.subplots(figsize=(9,5.2))
            for pat,g in multi.groupby('pattern'):
                g=g.sort_values('rate'); ax.plot(g.rate,g[metric],marker='o',label=pat)
            if clean is not None: ax.axhline(float(clean[metric]),linestyle='--',linewidth=1.2,label='Clean baseline')
            ax.set(xlabel='Missing rate',ylabel=metric,title=f'{metric} under multiple local missing blocks'); ax.legend(ncol=4); ax.grid(alpha=.25); _save(fig,outdir/f'multiblock_{metric}.png')
    if len(core):
        gp=core.groupby('position')[['accuracy','macro_f1','mae','pearson']].mean().reset_index(); gp.to_csv(outdir/'missing_position_summary.csv',index=False)
        fig,ax=plt.subplots(figsize=(8,4.8)); x=np.arange(len(gp)); ax.bar(x-.18,gp.accuracy,.18,label='Accuracy'); ax.bar(x,gp.macro_f1,.18,label='Macro-F1'); ax.bar(x+.18,gp.pearson,.18,label='Pearson'); ax.set_xticks(x,gp.position); ax.set(title='Average effect of missing position',ylabel='Score'); ax.legend(); _save(fig,outdir/'missing_position_effect.png')
        sev=core.groupby('pattern')[['accuracy','macro_f1','mae','pearson']].mean().reset_index(); sev.to_csv(outdir/'missing_pattern_summary.csv',index=False)
        fig,ax=plt.subplots(figsize=(9,4.8)); order=sev.sort_values('macro_f1').pattern.tolist(); q=sev.set_index('pattern').loc[order]; x=np.arange(len(q)); ax.bar(x-.2,q.accuracy,.2,label='Accuracy'); ax.bar(x,q.macro_f1,.2,label='Macro-F1'); ax.bar(x+.2,q.pearson,.2,label='Pearson'); ax.set_xticks(x,order); ax.set(ylabel='Mean score',title='Average robustness by missing pattern'); ax.legend(); _save(fig,outdir/'missing_pattern_average_scores.png')
    if len(multi):
        multi.groupby('pattern')[['accuracy','macro_f1','mae','pearson']].mean().reset_index().to_csv(outdir/'multiblock_pattern_summary.csv',index=False)

def plot_router(router_npy,outdir):
    r=np.load(router_npy); names=['T','A','V','TA','TV','AV','TAV']; mean=r.mean(0)
    fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar(names,mean); ax.set(ylabel='Mean router weight',title='Mixture-of-experts routing distribution'); _save(fig,Path(outdir)/'router_mean_weights.png')

def plot_ensemble_weights(weights,names,outpath,title):
    fig,ax=plt.subplots(figsize=(max(7,len(names)*.8),4.8)); ax.bar(range(len(names)),weights); ax.set_xticks(range(len(names)),names,rotation=35,ha='right'); ax.set(ylabel='Ensemble weight',title=title); _save(fig,outpath)

def plot_q1_summary(df,outdir):
    outdir=Path(outdir)
    if 'duration_sec' in df:
        fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(df.duration_sec.dropna(),bins=20); ax.set(xlabel='Duration (s)',ylabel='Samples',title='Attachment 1 duration distribution'); _save(fig,outdir/'duration_distribution.png')
    if 'label' in df:
        fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(df.label.dropna(),bins=np.linspace(-3,3,25)); ax.set(xlabel='Sentiment intensity',ylabel='Samples',title='Attachment 1 sentiment intensity'); _save(fig,outdir/'sentiment_intensity_distribution.png')
    if 'annotation' in df:
        vc=df.annotation.value_counts(); fig,ax=plt.subplots(figsize=(6,4.5)); ax.bar(vc.index.astype(str),vc.values); ax.set(ylabel='Count',title='Attachment 1 polarity distribution'); _save(fig,outdir/'polarity_distribution.png')
    if {'duration_sec','label'}.issubset(df.columns):
        fig,ax=plt.subplots(figsize=(7,4.8)); ax.scatter(df.duration_sec,df.label,s=30,alpha=.65); ax.axhline(0,linestyle='--',linewidth=1); ax.set(xlabel='Duration (s)',ylabel='Sentiment intensity',title='Duration vs sentiment intensity'); ax.grid(alpha=.2); _save(fig,outdir/'duration_vs_sentiment.png')
    if 'video_id' in df:
        vc=df.video_id.astype(str).value_counts().sort_values(ascending=False)
        fig,ax=plt.subplots(figsize=(10,4.8)); ax.bar(np.arange(len(vc)),vc.values); ax.set(xlabel='Video ID (ranked)',ylabel='Clip count',title='Number of selected clips per source video'); ax.set_xticks([]); _save(fig,outdir/'clips_per_video_id.png')
    if 'exists' in df:
        vc=df.exists.value_counts().reindex([True,False],fill_value=0); fig,ax=plt.subplots(figsize=(5.5,4.2)); ax.bar(['Found','Missing'],vc.values); ax.set(ylabel='Samples',title='Attachment 1 file-integrity audit'); _save(fig,outdir/'file_integrity_audit.png')

def plot_global_shapley(explain_csv,outdir):
    d=pd.read_csv(explain_csv); cols=['shapley_text','shapley_audio','shapley_vision']; means=d[cols].abs().mean()
    fig,ax=plt.subplots(figsize=(7,4.5)); ax.bar(['Text','Audio','Vision'],means.values); ax.set(ylabel='Mean |Shapley contribution|',title='Global modality contribution'); _save(fig,Path(outdir)/'global_modality_shapley.png')


def plot_q3_summary(explain_csv,outdir,importance_dir=None):
    d=pd.read_csv(explain_csv,dtype={'id':str}); outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    # normalized contribution distributions
    cols=['contribution_text','contribution_audio','contribution_vision']
    if set(cols).issubset(d.columns):
        fig,ax=plt.subplots(figsize=(7.5,4.8)); ax.boxplot([d[c].to_numpy(float) for c in cols],tick_labels=['Text','Audio','Vision'],showmeans=True); ax.set(ylabel='Normalized |Shapley| contribution',title='Sample-wise modality contribution distribution'); ax.set_ylim(0,1); ax.grid(axis='y',alpha=.2); _save(fig,outdir/'modality_contribution_boxplot.png')
        means=d[cols].mean(); fig,ax=plt.subplots(figsize=(7,4.5)); ax.bar(['Text','Audio','Vision'],means.values); ax.set(ylim=(0,1),ylabel='Mean normalized contribution',title='Mean modality contribution'); _save(fig,outdir/'mean_modality_contribution.png')
    if 'main_modality' in d:
        vc=d.main_modality.value_counts().reindex(['Text','Audio','Vision'],fill_value=0); fig,ax=plt.subplots(figsize=(6.5,4.5)); ax.bar(vc.index,vc.values); ax.set(ylabel='Samples',title='Main reference modality across Attachment 4'); _save(fig,outdir/'main_modality_counts.png')
    if {'pred_label','main_modality'}.issubset(d.columns):
        tab=pd.crosstab(d.pred_label,d.main_modality).reindex(index=['Negative','Neutral','Positive'],columns=['Text','Audio','Vision'],fill_value=0)
        fig,ax=plt.subplots(figsize=(7,4.8)); im=ax.imshow(tab.to_numpy(),aspect='auto',cmap='Blues'); ax.set_xticks(range(3),tab.columns); ax.set_yticks(range(3),tab.index); ax.set(xlabel='Main modality',ylabel='Predicted polarity',title='Predicted polarity × main modality');
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]): ax.text(j,i,str(int(tab.iloc[i,j])),ha='center',va='center')
        fig.colorbar(im,ax=ax); _save(fig,outdir/'polarity_by_main_modality.png')
    if {'p_negative','p_neutral','p_positive'}.issubset(d.columns):
        probs=d[['p_negative','p_neutral','p_positive']].to_numpy(float); conf=probs.max(1)
        fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(conf,bins=np.linspace(0,1,16)); ax.set(xlabel='Maximum class probability',ylabel='Samples',title='Attachment 4 prediction confidence'); _save(fig,outdir/'prediction_confidence.png')
    if 'pred_regression' in d:
        fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(d.pred_regression,bins=np.linspace(-3,3,19)); ax.axvline(0,linestyle='--'); ax.set(xlabel='Predicted sentiment intensity',ylabel='Samples',title='Attachment 4 predicted intensity distribution'); _save(fig,outdir/'predicted_intensity_distribution.png')
    # Local evidence position distribution, if importance arrays exist.
    if importance_dir:
        importance_dir=Path(importance_dir); allpos={m:[] for m in ['text','audio','vision']}
        for sid in d.id.astype(str):
            for m in allpos:
                p=importance_dir/f'{sid}_{m}.npy'
                if p.exists():
                    a=np.load(p); allpos[m].append(int(np.argmax(a)) if len(a) else -1)
        if any(allpos.values()):
            fig,ax=plt.subplots(figsize=(9,4.8)); bins=np.arange(-.5,50.5,2)
            for m,label in [('text','Text'),('audio','Audio'),('vision','Vision')]:
                if allpos[m]: ax.hist(allpos[m],bins=bins,alpha=.45,label=label)
            ax.set(xlabel='Most important aligned position',ylabel='Samples',title='Distribution of local evidence positions'); ax.legend(); _save(fig,outdir/'top_evidence_position_distribution.png')
