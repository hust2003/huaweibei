"""Common-backbone regression development; official train/valid only, test sealed."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from msa.ablations import configure_ablation
from msa.checkpoint import save_research_checkpoint,fingerprint
from msa.data import AlignedDataset,collate_batch
from msa.factory import build_model
from msa.missing import apply_fixed_missing
from msa.public_metrics import mosi_metrics
from msa.utils import move_to_device

MODELS={'P0':('proposed','A0'),'P2':('proposed','A2'),'P3':('proposed','A3'),
        'LF':('late_fusion',None),'TEXT':('text_only',None),
        'B0':('proposed','A0'),'B2':('proposed','A2'),'B3':('proposed','A3'),'BZ':('proposed','A0')}


def configuration(args,train):
    cfg=json.loads(args.protocol.read_text())
    family,ablation=MODELS[args.model]
    cfg.update(model_family=family,model_id=args.model,dataset=args.dataset,seed=args.seed,
               audio_dim=int(train.d['audio'].shape[-1]),vision_dim=int(train.d['vision'].shape[-1]),
               max_len=int(train.d['audio'].shape[1]),protocol_sha256=fingerprint(args.protocol)['sha256'])
    if ablation: cfg=configure_ablation(cfg,ablation)
    else: cfg.update(ablation=args.model,w_consistency=0.,w_impute=0.)
    if args.model.startswith('B'):
        cfg.update(context_completion=True,context_information='zero_control' if args.model=='BZ' else 'observed',
            context_description='Shared position/modality-query attention over observed intra/cross-modal latents only; add projected context to the original pointwise imputation condition. No clean targets enter context. Independent exploratory architecture version, not a proven contribution.')
    return cfg


def paired_objective(model,clean,corrupt,cfg):
    observed=model(clean); missing=model(corrupt)
    lc=F.smooth_l1_loss(observed['regression'],clean['regression'],beta=cfg['huber_beta'])
    lm=F.smooth_l1_loss(missing['regression'],clean['regression'],beta=cfg['huber_beta'])
    consistency=lc.new_zeros(()); reconstruction=lc.new_zeros(())
    if cfg['w_consistency']:
        consistency=F.mse_loss(missing['regression'],observed['regression'].detach())
        consistency=consistency+.25*F.mse_loss(missing['embedding'],observed['embedding'].detach())
    if cfg['w_impute']:
        terms=[]
        for modality in ('text','audio','vision'):
            mask=corrupt[f'synthetic_missing_{modality}']
            if not mask.any(): continue
            diff=(missing['imputed'][modality]-observed['modal_latents'][modality].detach()).square()
            lv=missing['impute_logvar'][modality]
            value=.5*diff if cfg['imputation_objective']=='unit_variance_mse' else .5*(diff*torch.exp(-lv)+lv)
            terms.append(value[mask].mean())
        if terms: reconstruction=torch.stack(terms).mean()
    loss=cfg['clean_loss_weight']*lc+lm+cfg['w_consistency']*consistency+cfg['w_impute']*reconstruction
    return loss,{'clean':float(lc.detach()),'corrupt':float(lm.detach()),
                 'consistency':float(consistency.detach()),'imputation':float(reconstruction.detach())}


@torch.inference_mode()
def predict(model,loader):
    model.eval(); rows=[]
    for batch in loader:
        out=model(move_to_device(batch,torch.device('cuda')))
        reg=out['regression'].float().cpu().numpy()
        probabilities=out['probs'].float().cpu().numpy()
        for i,sid in enumerate(batch['id']):
            rows.append({'id':sid,'true_class':int(batch['classification'][i]),
                'true_regression':float(batch['regression'][i]),'pred_class':0 if reg[i]<0 else 2 if reg[i]>0 else 1,
                'pred_regression':float(reg[i]),'p_negative':float(probabilities[i,0]),
                'p_neutral':float(probabilities[i,1]),'p_positive':float(probabilities[i,2])})
    frame=pd.DataFrame(rows)
    return frame,mosi_metrics(frame.true_class,frame.pred_class,frame.true_regression,frame.pred_regression)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=ROOT/'research/configs/publication_v1.json')
    parser.add_argument('--dataset',choices=['mosi','mosei'],default='mosi')
    parser.add_argument('--model',choices=list(MODELS),required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed); torch.backends.cudnn.benchmark=False
    data=ROOT/f'data/public/{args.dataset}/aligned_50.pkl'
    train=AlignedDataset(data,'train'); valid=AlignedDataset(data,'valid')
    expected=(1284,229) if args.dataset=='mosi' else (16326,1871)
    if (len(train),len(valid))!=expected: raise RuntimeError('Unexpected official train/valid split')
    cfg=configuration(args,train)
    (args.output/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    if shutil.disk_usage(args.output).free<3*2**30: raise RuntimeError('Insufficient data-disk headroom')
    model=build_model(cfg).cuda()
    (args.output/'parameters.json').write_text(json.dumps({'total':sum(p.numel() for p in model.parameters()),
        'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'bert':sum(p.numel() for p in model.bert.parameters()),
        'note':'Stored parameters; not active FLOPs or timing.'},indent=2))
    text_ids={id(p) for p in model.bert.parameters()}
    parameter_groups=[
        {'params':[p for p in model.parameters() if p.requires_grad and id(p) not in text_ids],'lr':cfg['lr']},
        {'params':[p for p in model.bert.parameters() if p.requires_grad],'lr':cfg['text_lr']}]
    if hasattr(model,'optimizer_groups'): parameter_groups=model.optimizer_groups(cfg)
    optimizer=torch.optim.AdamW(parameter_groups,weight_decay=cfg['weight_decay'])
    (args.output/'optimizer_groups.json').write_text(json.dumps([
        {'group':i,'parameters':sum(p.numel() for p in group['params']),
         'lr':group['lr'],'weight_decay':group['weight_decay']} for i,group in enumerate(optimizer.param_groups)],indent=2))
    loader=DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,collate_fn=collate_batch,
                      generator=torch.Generator().manual_seed(args.seed),num_workers=0)
    val_loader=DataLoader(valid,batch_size=cfg['eval_batch_size'],shuffle=False,collate_fn=collate_batch,num_workers=0)
    nominal_updates=math.ceil(len(loader)/cfg['grad_accum'])*cfg['epochs']; warmup=int(nominal_updates*cfg['warmup_ratio'])
    def multiplier(step):
        if step<warmup: return (step+1)/max(warmup,1)
        return .5*(1+math.cos(math.pi*min(1.,(step-warmup)/max(nominal_updates-warmup,1))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier); scaler=torch.amp.GradScaler('cuda')
    trace=args.output/'mask_trace'; trace.mkdir(); best=math.inf; bad=0; history=[]; updates=0; skipped=0
    started=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,cfg['epochs']+1):
        model.train(); optimizer.zero_grad(set_to_none=True); epoch_started=time.perf_counter(); losses=[]; traces=[]; ids=[]
        for step,batch in enumerate(loader):
            # CPU, sample-keyed mask generation has no dependency on torch/dropout RNG.
            corrupted=apply_fixed_missing(batch,mask_seed=cfg['mask_seed']+epoch*1000000,
                prob=cfg['missing_prob'],min_rate=cfg['min_missing_rate'],max_rate=cfg['max_missing_rate'],
                synchronous_prob=cfg['synchronous_block_prob'],pattern_weights=cfg['missing_pattern_weights'],
                multiblock_prob=cfg['missing_multiblock_prob'],min_blocks=cfg['missing_min_blocks'],
                max_blocks=cfg['missing_max_blocks'],extra_independent_prob=cfg['missing_extra_independent_prob'])
            requested=torch.stack([corrupted[f'requested_missing_{m}'] for m in ('text','audio','vision')],1).numpy()
            traces.append(np.packbits(requested,axis=-1)); ids.extend(batch['id'])
            clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(corrupted,torch.device('cuda'))
            with torch.amp.autocast('cuda',dtype=torch.float16): loss,parts=paired_objective(model,clean,corrupt,cfg)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            accum=min(cfg['grad_accum'],len(loader)-(step//cfg['grad_accum'])*cfg['grad_accum'])
            scaler.scale(loss/accum).backward(); losses.append(float(loss.detach())); del loss,clean,corrupt
            if (step+1)%cfg['grad_accum']==0 or step+1==len(loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
                previous=scaler.get_scale(); scaler.step(optimizer); scaler.update()
                if scaler.get_scale()<previous: skipped+=1
                else: updates+=1; scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        order=np.argsort(ids)
        np.savez_compressed(trace/f'epoch_{epoch:02d}.npz',ids=np.asarray(ids)[order],
                            requested_missing_packed=np.concatenate(traces)[order],sequence_length=cfg['max_len'])
        predictions,metrics=predict(model,val_loader)
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'completed_updates':updates,'skipped_updates':skipped,
             'epoch_seconds':time.perf_counter()-epoch_started,**metrics}
        history.append(row); pd.DataFrame(history).to_csv(args.output/'history.csv',index=False)
        (args.output/'history.json').write_text(json.dumps(history,indent=2))
        if metrics['mae']<best:
            best=metrics['mae']; best_epoch=epoch; best_metrics=metrics; bad=0
            info=save_research_checkpoint(model,args.output/'checkpoints/best.pt',
                {'epoch':epoch,'metrics':metrics,'selection_metric':'mae','selection_value':best,'completed_updates':updates},compact=True)
            (args.output/'checkpoint_info.json').write_text(json.dumps(info,indent=2))
            predictions.to_csv(args.output/'predictions.csv',index=False)
        else: bad+=1
        print(json.dumps(dict(row,best_epoch=best_epoch,best_valid_mae=best),ensure_ascii=False),flush=True)
        if bad>=cfg['patience']: break
    report={'status':'publication_development_validation_selected','protocol_id':cfg['protocol_id'],
        'dataset':'standard_'+args.dataset,'model_id':args.model,'ablation':args.model,'seed':args.seed,
        'mask_seed':cfg['mask_seed'],'split':'valid','n':len(valid),'train_n':len(train),
        'best_epoch':best_epoch,'epochs_completed':len(history),'metrics':best_metrics,
        'completed_updates':updates,'skipped_updates':skipped,'training_seconds':time.perf_counter()-started,
        'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'test_evaluated':False,
        'note':'Common BERT-base regression protocol; not comparable to old large/joint-head cohort. Concurrent elapsed time is not an efficiency benchmark.'}
    (args.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
