"""100-update pipeline pilot; explicit initialization, no validation/test selection."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))

import numpy as np
import torch
from torch.utils.data import DataLoader
from msa.data import AlignedDataset,collate_batch
from msa.model import HighAccuracyMSA
from msa.losses import supervised_loss,consistency_imputation_loss
from msa.missing import apply_block_missing
from msa.utils import move_to_device


def gradient_report(model):
    frozen=[(n,p) for n,p in model.bert.named_parameters()
            if n.startswith('embeddings.') or any(n.startswith(f'encoder.layer.{i}.') for i in range(12))]
    report={'frozen_parameters':len(frozen),
            'frozen_have_no_gradients':all(not p.requires_grad and p.grad is None for _,p in frozen)}
    for i in range(12,model.bert.config.num_hidden_layers):
        grads=[p.grad for p in model.bert.encoder.layer[i].parameters() if p.grad is not None]
        report[f'bert_layer_{i}_gradient_l1']=sum(float(g.detach().abs().sum()) for g in grads)
    for name in ('imp_t','imp_a','imp_v','router'):
        grads=[p.grad for p in getattr(model,name).parameters() if p.grad is not None]
        report[f'{name}_gradient_l1']=sum(float(g.detach().abs().sum()) for g in grads)
    for name in ('imp_t','imp_a','imp_v'):
        grad=getattr(model,name).net[-1].weight.grad
        report[f'{name}_logvariance_gradient_l1']=0. if grad is None else float(grad[model.d:].abs().sum())
    report['passed']=(report['frozen_have_no_gradients'] and
                      all(math.isfinite(v) and v>0 for k,v in report.items() if k.endswith('_gradient_l1')))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/competition_aligned_50.pkl')
    initialization=parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--init-checkpoint',type=Path)
    initialization.add_argument('--pretrained-model',type=Path)
    parser.add_argument('--dataset',choices=['competition_full','mosi'],default='competition_full')
    parser.add_argument('--config',type=Path,default=ROOT/'legacy_training/configs/high_accuracy.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--grad-accum',type=int,default=4)
    parser.add_argument('--seed',type=int,default=1111)
    parser.add_argument('--mask-seed',type=int,default=20261115)
    args=parser.parse_args()
    if min(args.updates,args.batch_size,args.grad_accum)<=0: parser.error('update and batch counts must be positive')
    if args.dataset!='competition_full' and args.init_checkpoint:
        parser.error('Public datasets must use original pretrained weights, never the competition checkpoint')
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(args.mask_seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed); torch.set_num_threads(8)
    torch.backends.cudnn.benchmark=False
    ckpt=torch.load(args.init_checkpoint,map_location='cpu',weights_only=True) if args.init_checkpoint else None
    cfg=dict(ckpt['config']) if ckpt else json.loads(args.config.read_text(encoding='utf-8'))
    ds=AlignedDataset(args.data,'train')
    init_kind='competition_checkpoint_engineering_warmstart' if ckpt else 'original_pretrained_public_pipeline_pilot'
    evaluation_object='competition_warmstart_engineering_only' if ckpt else 'public_original_pretrained_pipeline_pilot'
    cfg.update(text_model=str(ROOT/'legacy_inference/hf/bert-large-uncased') if ckpt else str(args.pretrained_model.resolve()),
               local_files_only=True,hf_cache_dir=None,gradient_checkpointing=True,
               seed=args.seed,mask_seed=args.mask_seed,batch_size=args.batch_size,
               grad_accum=args.grad_accum,pilot_updates=args.updates,
               initialization=init_kind,
               initialization_checkpoint=str(args.init_checkpoint.resolve()) if args.init_checkpoint else None,
               dataset=args.dataset,audio_dim=int(ds.d['audio'].shape[-1]),vision_dim=int(ds.d['vision'].shape[-1]),
               max_len=int(ds.d['audio'].shape[1]),
               gradient_checkpointing_use_reentrant=False)
    cfg['pilot_note']='Constant learning rates and max missing rate 0.2; pipeline only. No valid/test selection or benchmark performance claims.'
    (args.output/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Loading independent research model: {init_kind}',flush=True)
    model=HighAccuracyMSA(cfg,checkpoint_state=ckpt['state_dict'] if ckpt else None).cuda().train()
    del ckpt
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=0,
                      collate_fn=collate_batch,generator=torch.Generator().manual_seed(args.seed))
    labels=np.asarray(ds.d['classification_labels']).reshape(-1).astype(int)
    counts=np.bincount(labels,minlength=3)
    weights=torch.tensor(len(ds)/(3*np.maximum(counts,1)),dtype=torch.float32,device='cuda')
    bert_ids={id(p) for p in model.bert.parameters()}
    opt=torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.requires_grad and id(p) not in bert_ids], 'lr':cfg['lr']},
        {'params':[p for p in model.bert.parameters() if p.requires_grad], 'lr':cfg.get('text_lr',8e-6)}
    ],weight_decay=cfg.get('weight_decay',1e-4))
    scaler=torch.amp.GradScaler('cuda')
    tracked=model.bert.encoder.layer[12].attention.self.query.weight
    before_high=tracked[:8,:8].detach().cpu().clone()
    before_frozen=model.bert.embeddings.word_embeddings.weight[:8,:8].detach().cpu().clone()
    iterator=iter(loader); completed=0; attempts=0; micro_count=0; samples=0; times=[]; losses=[]
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started=time.perf_counter()
    grad_report=None
    with (args.output/'history.csv').open('w',newline='',encoding='utf-8') as history, \
         (args.output/'mask_trace.jsonl').open('w',encoding='utf-8') as trace:
        writer=csv.DictWriter(history,fieldnames=['attempt','completed_updates','microbatches','mean_loss',
                                                'seconds','loss_scale','step_skipped','gradient_norm'])
        writer.writeheader()
        while completed<args.updates:
            attempts+=1
            if attempts>args.updates+20: raise RuntimeError('Too many skipped AMP optimizer updates')
            torch.cuda.synchronize(); tick=time.perf_counter(); opt.zero_grad(set_to_none=True); batch_losses=[]
            for _ in range(args.grad_accum):
                try: clean=next(iterator)
                except StopIteration:
                    iterator=iter(loader); clean=next(iterator)
                clean=move_to_device(clean,torch.device('cuda'))
                corrupt=apply_block_missing(clean,prob=cfg.get('missing_prob',.95),min_rate=.05,max_rate=.2,
                    synchronous_prob=cfg.get('synchronous_block_prob',.9),pattern_weights=cfg.get('missing_pattern_weights'),
                    multiblock_prob=cfg.get('missing_multiblock_prob',.8),min_blocks=1,max_blocks=5,
                    extra_independent_prob=cfg.get('missing_extra_independent_prob',.08))
                for i,sid in enumerate(clean['id']):
                    row={'microbatch':micro_count,'id':sid,'pattern':corrupt['synthetic_pattern'][i],
                         'content_positions':torch.where(clean['content_mask'][i])[0].tolist()}
                    for m in ('text','audio','vision'):
                        for key in ('original_obs','requested_missing','synthetic_missing'):
                            row[f'{key}_{m}']=torch.where(corrupt[f'{key}_{m}'][i])[0].tolist()
                    trace.write(json.dumps(row,separators=(',',':'))+'\n')
                trace.flush()
                with torch.amp.autocast('cuda',dtype=torch.float16):
                    oc=model(clean); om=model(corrupt)
                    lc,_=supervised_loss(oc,clean,cfg,weights); lm,_=supervised_loss(om,clean,cfg,weights)
                    la,_=consistency_imputation_loss(oc,om,corrupt,cfg)
                    total=cfg.get('clean_loss_weight',.35)*lc+lm+la
                if not torch.isfinite(total): raise RuntimeError('Nonfinite pilot training loss')
                scaler.scale(total/args.grad_accum).backward()
                batch_losses.append(float(total.detach())); micro_count+=1; samples+=len(clean['id'])
                del oc,om,total,lc,lm,la
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('grad_clip',2.))
            old_scale=scaler.get_scale()
            if grad_report is None and torch.isfinite(norm):
                grad_report=gradient_report(model)
                (args.output/'gradient_checks.json').write_text(json.dumps(grad_report,indent=2),encoding='utf-8')
                if not grad_report['passed']: raise RuntimeError('Full BERT frozen/upper/imputation/router gradient audit failed')
                print('Full BERT gradient checks passed',flush=True)
            scaler.step(opt); scaler.update(); skipped=scaler.get_scale()<old_scale
            torch.cuda.synchronize(); elapsed=time.perf_counter()-tick
            if not skipped:
                completed+=1; times.append(elapsed); losses.append(float(np.mean(batch_losses)))
            writer.writerow({'attempt':attempts,'completed_updates':completed,'microbatches':micro_count,
                             'mean_loss':float(np.mean(batch_losses)),'seconds':elapsed,
                             'loss_scale':scaler.get_scale(),'step_skipped':skipped,'gradient_norm':float(norm)})
            history.flush()
            if completed%10==0 or skipped or completed==1:
                print(f'updates={completed}/{args.updates} attempts={attempts} loss={np.mean(batch_losses):.5f} seconds={elapsed:.3f} skipped={skipped}',flush=True)
    torch.cuda.synchronize(); training_seconds=time.perf_counter()-started
    high_delta=float((tracked[:8,:8].detach().cpu()-before_high).abs().max())
    frozen_equal=torch.equal(before_frozen,model.bert.embeddings.word_embeddings.weight[:8,:8].detach().cpu())
    if high_delta==0 or not frozen_equal: raise RuntimeError('Actual BERT parameter update/freeze check failed')
    measured=times[2:] if len(times)>2 else times
    seconds_per_update=float(np.mean(measured))
    updates_per_epoch=math.ceil(len(loader)/args.grad_accum)
    report={'status':'pipeline_pilot_passed','evaluation_object':evaluation_object,
            'dataset':args.dataset,'split':'train','seed':args.seed,'mask_seed':args.mask_seed,
            'completed_updates':completed,'attempts':attempts,'microbatches':micro_count,'samples_seen':samples,
            'batch_size':args.batch_size,'grad_accum':args.grad_accum,
            'training_seconds':training_seconds,'seconds_per_update_excluding_first_two':seconds_per_update,
            'peak_gpu_memory_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_gpu_memory_reserved_bytes':torch.cuda.max_memory_reserved(),
            'parameters':sum(p.numel() for p in model.parameters()),
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'first_10_mean_loss':float(np.mean(losses[:10])),'last_10_mean_loss':float(np.mean(losses[-10:])),
            'upper_bert_parameter_max_abs_delta_on_probe':high_delta,'frozen_embedding_probe_unchanged':frozen_equal,
            'estimated_40_epoch_training_hours_excluding_validation_and_checkpoint_io':40*updates_per_epoch*seconds_per_update/3600,
            'estimate_scope':'Extrapolated from this pipeline pilot at max missing rate 0.2; not a measured full training run.',
            'initialization_checkpoint':str(args.init_checkpoint.resolve()) if args.init_checkpoint else None,
            'original_pretrained_model':str(args.pretrained_model.resolve()) if args.pretrained_model else None,
            'note':'No validation/test performance claim; fixed constant learning rates; not a full formal benchmark run.'}
    checkpoints=args.output/'checkpoints'; checkpoints.mkdir(exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'config':cfg,'completed_updates':completed,
                'purpose':evaluation_object,'source_checkpoint':str(args.init_checkpoint.resolve()) if args.init_checkpoint else None},
               checkpoints/'pilot_last.pt')
    (args.output/'pilot.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
