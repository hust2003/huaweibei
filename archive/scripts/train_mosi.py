"""First full A0 MOSI run, original pretrained initialization, validation selection only."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time
import shutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from msa.data import AlignedDataset,collate_batch
from msa.model import HighAccuracyMSA
from msa.missing import apply_block_missing
from msa.losses import supervised_loss,consistency_imputation_loss
from msa.metrics import joint_score
from msa.public_metrics import mosi_metrics
from msa.utils import move_to_device
from msa.ablations import configure_ablation,VARIANTS
from msa.checkpoint import prepare_reference,save_research_checkpoint


@torch.inference_mode()
def predict(model,loader):
    model.eval(); rows=[]
    for batch in loader:
        inputs=move_to_device(batch,torch.device('cuda')); output=model(inputs)
        probabilities=output['probs'].cpu().numpy(); regression=output['regression'].cpu().numpy()
        for i,sid in enumerate(batch['id']):
            rows.append({'id':sid,'true_class':int(batch['classification'][i]),
                         'true_regression':float(batch['regression'][i]),'pred_class':int(probabilities[i].argmax()),
                         'pred_regression':float(regression[i]),'p_negative':float(probabilities[i,0]),
                         'p_neutral':float(probabilities[i,1]),'p_positive':float(probabilities[i,2])})
    frame=pd.DataFrame(rows)
    metrics=mosi_metrics(frame.true_class,frame.pred_class,frame.true_regression,frame.pred_regression)
    return frame,metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'data/public/mosi/aligned_50.pkl')
    parser.add_argument('--pretrained-model',type=Path,default=ROOT/'data/pretrained/bert-large-uncased')
    parser.add_argument('--seed',type=int,default=1111); parser.add_argument('--mask-seed',type=int,default=20261115)
    parser.add_argument('--epochs',type=int,default=40); parser.add_argument('--patience',type=int,default=8)
    parser.add_argument('--ablation',choices=list(VARIANTS),default='A0')
    parser.add_argument('--checkpoint-format',choices=['compact','full'],default='compact')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    random.seed(args.mask_seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8); torch.backends.cudnn.benchmark=False
    train=AlignedDataset(args.data,'train'); valid=AlignedDataset(args.data,'valid')
    if len(train)!=1284 or len(valid)!=229: raise RuntimeError('Unexpected standard MOSI train/valid counts')
    cfg=json.loads((ROOT/'legacy_training/configs/high_accuracy.json').read_text())
    cfg.update(dataset='mosi',ablation=args.ablation,seed=args.seed,mask_seed=args.mask_seed,
               text_model=str(args.pretrained_model.resolve()),local_files_only=True,hf_cache_dir=None,
               audio_dim=int(train.d['audio'].shape[-1]),vision_dim=int(train.d['vision'].shape[-1]),
               max_len=int(train.d['audio'].shape[1]),epochs=args.epochs,patience=args.patience,
               initialization='AutoDL_original_pretrained_no_competition_checkpoint',
               gradient_checkpointing=True,gradient_checkpointing_use_reentrant=False,
               selection='clean valid sign_accuracy + macro_f1 + Pearson - MAE/3',
               metric_protocol='Binary from regression >=0 including zeros and >0 excluding true zeros, matching MMSA regression evaluation. Acc7=np.rint after clip[-3,3].',
               validation_only=True,test_evaluated=False)
    cfg=configure_ablation(cfg,args.ablation)
    (args.output/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    tr_loader=DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,num_workers=0,
                        collate_fn=collate_batch,generator=torch.Generator().manual_seed(args.seed))
    va_loader=DataLoader(valid,batch_size=16,shuffle=False,num_workers=0,collate_fn=collate_batch)
    labels=np.asarray(train.d['classification_labels']).reshape(-1).astype(int); counts=np.bincount(labels,minlength=3)
    class_weights=torch.tensor(len(train)/(3*np.maximum(counts,1)),dtype=torch.float32,device='cuda')
    model=HighAccuracyMSA(cfg).cuda()
    if args.checkpoint_format=='compact': prepare_reference(model)
    if shutil.disk_usage(args.output).free<3*2**30: raise RuntimeError('Less than 3GiB data-disk headroom before training')
    text_ids={id(p) for p in model.bert.parameters()}
    optimizer=torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.requires_grad and id(p) not in text_ids],'lr':cfg['lr']},
        {'params':[p for p in model.bert.parameters() if p.requires_grad],'lr':cfg['text_lr']}
    ],weight_decay=cfg['weight_decay'])
    accum=int(cfg['grad_accum']); nominal_updates=math.ceil(len(tr_loader)/accum)*args.epochs
    warmup=int(nominal_updates*cfg['warmup_ratio'])
    def multiplier(step):
        if step<warmup: return (step+1)/max(warmup,1)
        return .5*(1+math.cos(math.pi*min(1.,(step-warmup)/max(nominal_updates-warmup,1))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    scaler=torch.amp.GradScaler('cuda'); best=-math.inf; best_metrics=None; best_epoch=None
    bad=0; updates=0; skipped=0; history=[]; checkpoints=args.output/'checkpoints'; checkpoints.mkdir()
    torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
    with (args.output/'augmentation_stats.csv').open('w',newline='',encoding='utf-8') as handle:
        fields=['epoch','modality','content_positions','original_observed','requested_missing','new_missing','final_missing']
        stats_writer=csv.DictWriter(handle,fieldnames=fields); stats_writer.writeheader()
        for epoch in range(1,args.epochs+1):
            model.train(); losses=[]; epoch_started=time.perf_counter()
            max_rate=.2+(.5-.2)*(epoch-1)/max(args.epochs-1,1)
            stats={m:{k:0 for k in fields[2:]} for m in ('text','audio','vision')}
            optimizer.zero_grad(set_to_none=True)
            for step,batch in enumerate(tr_loader):
                clean=move_to_device(batch,torch.device('cuda'))
                corrupt=apply_block_missing(clean,prob=cfg['missing_prob'],min_rate=cfg['min_missing_rate'],max_rate=max_rate,
                    synchronous_prob=cfg['synchronous_block_prob'],pattern_weights=cfg['missing_pattern_weights'],
                    multiblock_prob=cfg['missing_multiblock_prob'],min_blocks=cfg['missing_min_blocks'],
                    max_blocks=cfg['missing_max_blocks'],extra_independent_prob=cfg['missing_extra_independent_prob'])
                for m in stats:
                    stats[m]['content_positions']+=int(clean['content_mask'].sum())
                    stats[m]['original_observed']+=int(clean[f'original_obs_{m}'].sum())
                    stats[m]['requested_missing']+=int(corrupt[f'requested_missing_{m}'].sum())
                    stats[m]['new_missing']+=int(corrupt[f'synthetic_missing_{m}'].sum())
                    stats[m]['final_missing']+=int((clean['content_mask']&~corrupt[f'obs_{m}']).sum())
                actual_accum=min(accum,len(tr_loader)-(step//accum)*accum)
                with torch.amp.autocast('cuda',dtype=torch.float16):
                    oc=model(clean); om=model(corrupt)
                    lc,_=supervised_loss(oc,clean,cfg,class_weights); lm,_=supervised_loss(om,clean,cfg,class_weights)
                    auxiliary,_=consistency_imputation_loss(oc,om,corrupt,cfg)
                    loss=cfg['clean_loss_weight']*lc+lm+auxiliary
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                scaler.scale(loss/actual_accum).backward(); losses.append(float(loss.detach()))
                del oc,om,lc,lm,auxiliary,loss
                if (step+1)%accum==0 or step+1==len(tr_loader):
                    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
                    previous_scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
                    if scaler.get_scale()<previous_scale: skipped+=1
                    else: updates+=1; scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            predictions,metrics=predict(model,va_loader); score=joint_score(metrics)
            row={'epoch':epoch,'train_loss':float(np.mean(losses)),'max_missing_rate':max_rate,
                 'joint_score':score,'completed_updates':updates,'skipped_updates':skipped,
                 'epoch_seconds':time.perf_counter()-epoch_started,**metrics}
            history.append(row)
            (args.output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            pd.DataFrame(history).to_csv(args.output/'history.csv',index=False)
            for m,values in stats.items(): stats_writer.writerow({'epoch':epoch,'modality':m,**values})
            handle.flush()
            if score>best:
                best=score; best_epoch=epoch; best_metrics=metrics; bad=0
                checkpoint_info=save_research_checkpoint(model,checkpoints/'best_joint.pt',
                    {'epoch':epoch,'metrics':metrics,'completed_updates':updates,'selection_score':score},
                    compact=args.checkpoint_format=='compact')
                (args.output/'checkpoint_info.json').write_text(json.dumps(checkpoint_info,indent=2),encoding='utf-8')
                predictions.to_csv(args.output/'predictions.csv',index=False)
            else: bad+=1
            print(json.dumps(dict(row,best_epoch=best_epoch,best_joint_score=best),ensure_ascii=False),flush=True)
            if bad>=args.patience: break
    report={'status':'mosi_single_seed_validation_selected','dataset':'standard_mosi','ablation':args.ablation,
            'evaluation_object':'single_model_original_pretrained_validation_selected','seed':args.seed,
            'mask_seed':args.mask_seed,'split':'valid','n':len(valid),'train_n':len(train),
            'best_epoch':best_epoch,'epochs_completed':len(history),'metrics':best_metrics,
            'training_seconds':time.perf_counter()-started,'completed_updates':updates,'skipped_updates':skipped,
            'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'test_evaluated':False,
            'note':'One seed, validation-selected; no mean/std or test/generalization claim. No competition initialization.'}
    (args.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
