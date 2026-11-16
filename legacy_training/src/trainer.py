from __future__ import annotations
import math, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .data import AlignedDataset,collate_batch
from .missing import apply_block_missing
from .model import HighAccuracyMSA
from .losses import supervised_loss,consistency_imputation_loss
from .metrics import compute_metrics,joint_score
from .utils import seed_everything,move_to_device,save_json,human_params


def class_weights_from_dataset(ds):
    ys=np.array([int(np.asarray(ds.d['classification_labels'][i]).reshape(-1)[0]) for i in range(len(ds))])
    cnt=np.bincount(ys,minlength=3).astype(float); w=cnt.sum()/(3*np.maximum(cnt,1)); return torch.tensor(w,dtype=torch.float32),cnt

@torch.no_grad()
def predict(model,loader,device):
    model.eval(); rows=[]; routers=[]
    for b in loader:
        ids=b['id']; y=b.get('classification'); r=b.get('regression'); b=move_to_device(b,device); o=model(b)
        p=o['probs'].detach().cpu().numpy(); rr=o['regression'].detach().cpu().numpy(); rt=o['router'].detach().cpu().numpy()
        for i,sid in enumerate(ids):
            row={'id':sid,'pred_class':int(p[i].argmax()),'pred_regression':float(rr[i]),
                 'p_negative':float(p[i,0]),'p_neutral':float(p[i,1]),'p_positive':float(p[i,2])}
            if y is not None: row['true_class']=int(y[i])
            if r is not None: row['true_regression']=float(r[i])
            rows.append(row); routers.append(rt[i])
    df=pd.DataFrame(rows); router=np.asarray(routers)
    metrics={}
    if 'true_class' in df and 'true_regression' in df:
        metrics=compute_metrics(df.true_class,df.pred_class,df.true_regression,df.pred_regression)
    return df,metrics,router


def _param_groups(model,cfg):
    text_ids=set()
    if model.bert is not None: text_ids={id(p) for p in model.bert.parameters()}
    main=[p for p in model.parameters() if p.requires_grad and id(p) not in text_ids]
    groups=[{'params':main,'lr':cfg['lr']}]
    if model.bert is not None:
        tp=[p for p in model.bert.parameters() if p.requires_grad]
        if tp: groups.append({'params':tp,'lr':cfg.get('text_lr',cfg['lr']*.15)})
    return groups


def train_one_seed(data_path,cfg,outdir,seed,device):
    seed_everything(seed); outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    cfg=dict(cfg); cfg['seed']=seed; save_json(cfg,outdir/'config.json')
    tr=AlignedDataset(data_path,'train'); va=AlignedDataset(data_path,'valid')
    cw,counts=class_weights_from_dataset(tr); cw=cw.to(device)
    train_loader=DataLoader(tr,batch_size=cfg['batch_size'],shuffle=True,num_workers=cfg.get('num_workers',2),pin_memory=True,collate_fn=collate_batch)
    valid_loader=DataLoader(va,batch_size=cfg.get('eval_batch_size',cfg['batch_size']),shuffle=False,num_workers=cfg.get('num_workers',2),pin_memory=True,collate_fn=collate_batch)
    model=HighAccuracyMSA(cfg).to(device); save_json({'class_counts':counts.tolist(),**human_params(model)},outdir/'model_info.json')
    opt=torch.optim.AdamW(_param_groups(model,cfg),weight_decay=cfg.get('weight_decay',1e-4))
    accum=int(cfg.get('grad_accum',1)); steps=math.ceil(len(train_loader)*cfg['epochs']/accum); warm=int(steps*cfg.get('warmup_ratio',.08))
    def lr_lambda(step):
        if step < warm: return float(step+1)/max(1,warm)
        progress=float(step-warm)/max(1,steps-warm)
        return 0.5*(1.0+math.cos(math.pi*min(1.0,progress)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda)
    scaler=torch.cuda.amp.GradScaler(enabled=(device.type=='cuda' and cfg.get('amp',True)))
    best={'classification':(-1e9,None),'regression':(-1e9,None),'joint':(-1e9,None)}; history=[]; bad=0
    for epoch in range(1,cfg['epochs']+1):
        model.train(); losses=[]; opt.zero_grad(set_to_none=True)
        # curriculum: gradually expand max missing rate
        frac=(epoch-1)/max(cfg['epochs']-1,1); maxr=cfg.get('max_missing_rate_start',.2)+(cfg.get('max_missing_rate',.5)-cfg.get('max_missing_rate_start',.2))*frac
        for step,clean in enumerate(train_loader,1):
            clean=move_to_device(clean,device)
            corrupt=apply_block_missing(
                clean,
                prob=cfg.get('missing_prob', .95),
                min_rate=cfg.get('min_missing_rate', .05),
                max_rate=maxr,
                synchronous_prob=cfg.get('synchronous_block_prob', .90),
                pattern_weights=cfg.get('missing_pattern_weights'),
                multiblock_prob=cfg.get('missing_multiblock_prob', .80),
                min_blocks=cfg.get('missing_min_blocks', 1),
                max_blocks=cfg.get('missing_max_blocks', 5),
                extra_independent_prob=cfg.get('missing_extra_independent_prob', .08),
            )
            with torch.cuda.amp.autocast(enabled=(device.type=='cuda' and cfg.get('amp',True))):
                oc=model(clean); om=model(corrupt)
                lc,_=supervised_loss(oc,clean,cfg,cw); lm,_=supervised_loss(om,clean,cfg,cw); la,_=consistency_imputation_loss(oc,om,corrupt,cfg)
                loss=(cfg.get('clean_loss_weight',.35)*lc+lm+la)/accum
            scaler.scale(loss).backward(); losses.append(float(loss.detach().cpu())*accum)
            if step%accum==0 or step==len(train_loader):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('grad_clip',2.0)); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        vdf,m,router=predict(model,valid_loader,device)
        cls_score=m['macro_f1']+m['accuracy']; reg_score=m['pearson']-m['mae']/3; js=joint_score(m)
        rec={'epoch':epoch,'train_loss':float(np.mean(losses)),'max_missing_rate':float(maxr),**m,'classification_score':cls_score,'regression_score':reg_score,'joint_score':js}
        history.append(rec); print(json.dumps(rec,ensure_ascii=False))
        save_json({'history':history},outdir/'history.json')
        improved=False
        for name,score in [('classification',cls_score),('regression',reg_score),('joint',js)]:
            if score>best[name][0]:
                best[name]=(score,epoch); improved=True
                torch.save({'state_dict':model.state_dict(),'config':cfg,'metrics':m,'epoch':epoch},outdir/f'best_{name}.pt')
                vdf.to_csv(outdir/f'valid_predictions_{name}.csv',index=False)
                np.save(outdir/f'valid_router_{name}.npy',router)
        if improved: bad=0
        else: bad+=1
        if bad>=cfg.get('patience',8): break
    save_json({'best':{k:{'score':v[0],'epoch':v[1]} for k,v in best.items()}},outdir/'best_summary.json')
    return best
