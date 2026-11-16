"""Evaluate a frozen development checkpoint on shared validation masks."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from msa.checkpoint import load_research_checkpoint,fingerprint
from msa.data import AlignedDataset,collate_batch
from msa.public_metrics import mosi_metrics
from msa.utils import move_to_device
from diagnose_research import apply_saved_mask


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--mask-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--reuse-completed',type=Path,help='Re-audit a complete preserved evaluation after a reporting/replay check failed')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(5)
    model,payload=load_research_checkpoint(args.checkpoint,'cuda')
    cfg=dict(model.cfg); epoch=payload['epoch']
    state=model.state_dict()
    if set(state)!=set(payload['state_dict']) or any(not torch.equal(v,state[k].cpu()) for k,v in payload['state_dict'].items()):
        raise RuntimeError('Loaded full checkpoint state is not bitwise identical')
    del payload,state
    if cfg.get('protocol_id')!='publication_v1': raise RuntimeError('Unexpected protocol')
    ds=AlignedDataset(ROOT/f"data/public/{cfg['dataset']}/aligned_50.pkl",'valid')
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,collate_fn=collate_batch,num_workers=0)
    protocol=json.loads((args.mask_dir/'protocol.json').read_text())
    masks=np.load(args.mask_dir/'fixed_masks.npz',allow_pickle=False)
    if masks['ids'].tolist()!=[ds[i]['id'] for i in range(len(ds))]: raise RuntimeError('Mask IDs differ from validation split')
    if protocol.get('split')!='valid': raise RuntimeError('Development evaluator accepts validation masks only')
    if protocol.get('dataset')!=cfg['dataset']: raise RuntimeError('Mask protocol dataset differs from checkpoint')
    if protocol['conditions'][0]['condition_id']!='clean' or masks['requested_missing'][0].any():
        raise RuntimeError('First evaluation condition must be an unchanged clean input')
    summaries=[]; predictions=[]; conditions=protocol['conditions']; reused=None
    if args.reuse_completed:
        old=json.loads((args.reuse_completed/'run.json').read_text())
        checkpoint_hash=fingerprint(args.checkpoint)['sha256']; mask_hash=fingerprint(args.mask_dir/'fixed_masks.npz')['sha256']
        if not any(x['sha256']==checkpoint_hash for x in old.get('checkpoints',[])) or not any(x['sha256']==mask_hash for x in old.get('data',[])):
            raise RuntimeError('Preserved evaluation source/checkpoint/masks differ')
        summary=pd.read_csv(args.reuse_completed/'missingness_summary.csv')
        saved=pd.read_csv(args.reuse_completed/'predictions.csv')
        expected=[s['condition_id'] for s in conditions]; ids=masks['ids'].tolist()
        if summary.condition_id.tolist()!=expected or len(saved)!=len(expected)*len(ds) or saved.duplicated(['condition_id','id']).any():
            raise RuntimeError('Preserved evaluation is incomplete')
        labels=[ds[i] for i in range(len(ds))]
        for spec in conditions:
            frame=saved[saved.condition_id==spec['condition_id']].copy()
            if frame.id.tolist()!=ids: raise RuntimeError('Preserved sample IDs differ')
            if not np.allclose(frame.true_regression,[float(x['regression']) for x in labels],atol=1e-12,rtol=0):
                raise RuntimeError('Preserved regression labels differ')
            if not np.array_equal(frame.true_class,[int(x['classification']) for x in labels]): raise RuntimeError('Preserved class labels differ')
            values=mosi_metrics(frame.true_class,frame.pred_class,frame.true_regression,frame.pred_regression)
            row=summary.set_index('condition_id').loc[spec['condition_id']]
            if max(abs(float(row[k])-value) for k,value in values.items())>1e-10: raise RuntimeError('Preserved metrics do not recompute')
            predictions.append(frame)
        summaries=summary.to_dict('records'); conditions=[]; reused=str(args.reuse_completed.resolve())
        summary.to_csv(args.output/'missingness_summary.csv',index=False)
        print('Re-audited complete preserved predictions and all condition metrics:',reused,flush=True)
    with torch.inference_mode():
        for ci,spec in enumerate(conditions):
            offset=0; rows=[]
            for batch in loader:
                stop=offset+len(batch['id']); inputs=move_to_device(batch,torch.device('cuda'))
                inputs=apply_saved_mask(inputs,masks['requested_missing'][ci,offset:stop])
                reg=model(inputs)['regression'].float().cpu().numpy()
                if not np.isfinite(reg).all(): raise RuntimeError('Nonfinite regression')
                for i,sid in enumerate(batch['id']):
                    rows.append({'condition_id':spec['condition_id'],'id':sid,
                        'true_class':int(batch['classification'][i]),'true_regression':float(batch['regression'][i]),
                        'pred_class':0 if reg[i]<0 else 2 if reg[i]>0 else 1,'pred_regression':float(reg[i])})
                offset=stop
            frame=pd.DataFrame(rows); predictions.append(frame)
            metrics=mosi_metrics(frame.true_class,frame.pred_class,frame.true_regression,frame.pred_regression)
            summaries.append({**spec,'dataset':cfg['dataset'],'split':'valid','model_id':cfg['model_id'],
                'protocol_id':cfg['protocol_id'],'seed':cfg['seed'],'mask_seed':protocol['mask_seed'],'n':len(ds),**metrics})
            pd.DataFrame(summaries).to_csv(args.output/'missingness_summary.csv',index=False)
            if ci%10==0 or ci+1==len(protocol['conditions']):
                print(f"{cfg['model_id']} seed{cfg['seed']}: {ci+1}/{len(protocol['conditions'])} validation conditions",flush=True)
    pd.concat(predictions,ignore_index=True).to_csv(args.output/'predictions.csv',index=False)
    training_predictions=args.checkpoint.parent.parent/'predictions.csv'
    stored=pd.read_csv(training_predictions).set_index('id')
    clean=predictions[0].set_index('id')
    replay_delta=float(np.max(np.abs(clean.pred_regression-stored.loc[clean.index].pred_regression)))
    reference=stored.loc[clean.index].pred_regression.to_numpy(); actual=clean.pred_regression.to_numpy()
    scaled=float(np.max(np.abs(actual-reference)/(1e-5+1e-5*np.abs(reference))))
    historical_close=bool(np.allclose(actual,reference,atol=1e-5,rtol=1e-5))
    # Historical in-training inference and architecture-only restoration can use
    # different GPU kernels. Verify restoration itself with a second independent
    # strict state load, instead of conflating the two comparisons.
    replay_model,replay_payload=load_research_checkpoint(args.checkpoint,'cuda')
    replay_state=replay_model.state_dict()
    if set(replay_state)!=set(replay_payload['state_dict']) or any(not torch.equal(v,replay_state[k].cpu()) for k,v in replay_payload['state_dict'].items()):
        raise RuntimeError('Second canonical reload state differs bitwise')
    del replay_payload,replay_state
    replay_values=[]
    with torch.inference_mode():
        for batch in loader:
            replay_values.extend(replay_model(move_to_device(batch,torch.device('cuda')))['regression'].float().cpu().tolist())
    canonical=np.asarray(replay_values)
    canonical_delta=float(np.max(np.abs(actual-canonical)))
    pd.DataFrame({'id':clean.index,'preserved_clean_prediction':actual,'independent_reload_prediction':canonical}).to_csv(args.output/'canonical_reload_predictions.csv',index=False)
    if not np.allclose(actual,canonical,atol=1e-5,rtol=1e-5):
        raise RuntimeError(f'Independent canonical checkpoint reload differs: {canonical_delta}')
    sign=lambda x:np.where(x<0,0,np.where(x>0,2,1))
    flips=int(np.count_nonzero(sign(actual)!=sign(reference)))
    mae_delta=float(np.mean(np.abs(actual-clean.true_regression.to_numpy()))-np.mean(np.abs(reference-clean.true_regression.to_numpy())))
    if not historical_close and (replay_delta>1e-4 or flips or abs(mae_delta)>1e-5):
        raise RuntimeError(f'Historical training prediction discrepancy requires review: max={replay_delta}, sign_changes={flips}, MAE_delta={mae_delta}')
    report={'status':'publication_validation_masks_evaluated','protocol_id':cfg['protocol_id'],
        'model_id':cfg['model_id'],'seed':cfg['seed'],'dataset':cfg['dataset'],'split':'valid',
        'n':len(ds),'conditions':len(summaries),'checkpoint_epoch':epoch,
        'checkpoint':fingerprint(args.checkpoint),'fixed_masks':fingerprint(args.mask_dir/'fixed_masks.npz'),
        'checkpoint_clean_prediction_max_delta':replay_delta,'test_evaluated':False,
        'checkpoint_state_bitwise_verified':True,'checkpoint_replay_atol':1e-5,'checkpoint_replay_rtol':1e-5,
        'checkpoint_replay_max_scaled_error':scaled,
        'checkpoint_replay_binary_sign_flips':flips,
        'historical_prediction_within_original_mixed_tolerance':historical_close,
        'historical_clean_mae_delta':mae_delta,
        'canonical_independent_reload_max_delta':canonical_delta,
        'canonical_independent_reload_state_bitwise_verified':True,
        'numerical_replay_policy':'Independent strict state reload, predictions atol=rtol=1e-5. Historical in-training prediction discrepancy additionally audited; if outside original mixed tolerance, require max_abs<=1e-4, no sign changes, abs(MAE_delta)<=1e-5. Uniform for all methods; original failed records retained.',
        'reused_complete_predictions_from':reused,
        'note':'Regression-based metrics. Same-sample repeated conditions are not independent statistical replicates.'}
    (args.output/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (args.output/'config.json').write_text(json.dumps({'model':cfg,'evaluation_protocol':protocol},ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
