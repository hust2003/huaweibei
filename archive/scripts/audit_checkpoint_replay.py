"""Separate state restoration from historical GPU prediction roundoff."""
import argparse
import gc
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


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(5)
    record=json.loads((args.evaluation/'run.json').read_text())
    checkpoint=Path(record['checkpoints'][0]['path']); training=checkpoint.parent.parent
    cfg=json.loads((training/'config.json').read_text()); source=fingerprint(checkpoint)
    if source!=record['checkpoints'][0]: raise RuntimeError('Checkpoint changed since the preserved evaluation')
    ds=AlignedDataset(ROOT/f"data/public/{cfg['dataset']}/aligned_50.pkl",'valid')
    loader=DataLoader(ds,batch_size=cfg['eval_batch_size'],shuffle=False,collate_fn=collate_batch)
    ids=[ds[i]['id'] for i in range(len(ds))]
    historical=pd.read_csv(training/'predictions.csv').set_index('id').loc[ids]
    preserved=pd.read_csv(args.evaluation/'predictions.csv'); preserved=preserved[preserved.condition_id=='clean'].set_index('id').loc[ids]
    frame=historical[['true_class','true_regression']].copy()
    frame['training_prediction']=historical.pred_regression;frame['preserved_evaluation_prediction']=preserved.pred_regression
    if not np.array_equal(frame.true_regression,preserved.true_regression): raise RuntimeError('Labels differ')
    passes=[]
    for index in range(2):
        model,payload=load_research_checkpoint(checkpoint,'cuda'); state=model.state_dict()
        if set(state)!=set(payload['state_dict']) or any(not torch.equal(value,state[key].cpu()) for key,value in payload['state_dict'].items()):
            raise RuntimeError('Checkpoint state differs bitwise')
        del payload,state
        values=[]
        with torch.inference_mode():
            for batch in loader: values.extend(model(move_to_device(batch,torch.device('cuda')))['regression'].float().cpu().tolist())
        frame[f'canonical_reload_{index}']=values; passes.append(np.asarray(values))
        del model;gc.collect();torch.cuda.empty_cache()
    reports=[]; baseline=frame.training_prediction.to_numpy()
    for name in frame.columns[2:]:
        value=frame[name].to_numpy(); sign=lambda x:np.where(x<0,0,np.where(x>0,2,1))
        metrics=mosi_metrics(frame.true_class,sign(value),frame.true_regression,value)
        reports.append({'prediction':name,'max_abs_vs_training':float(np.max(np.abs(value-baseline))),
            'mean_abs_vs_training':float(np.mean(np.abs(value-baseline))),
            'sign_changes_vs_training':int(np.count_nonzero(sign(value)!=sign(baseline))),**metrics})
    current_delta=float(np.max(np.abs(passes[0]-passes[1])))
    result={'checkpoint':source,'dataset':cfg['dataset'],'model_id':cfg['model_id'],'seed':cfg['seed'],
        'state_bitwise_identical_both_reloads':True,'canonical_reload_max_delta':current_delta,
        'canonical_reload_allclose_atol_rtol_1e5':bool(np.allclose(passes[0],passes[1],atol=1e-5,rtol=1e-5)),
        'historical_comparisons':reports,'batch_size':cfg['eval_batch_size'],'test_evaluated':False,
        'backend':{'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'float32_matmul_precision':torch.get_float32_matmul_precision()},
        'scope':'Clean validation only. No weights, thresholds, predictions or failed records are altered by this diagnostic.'}
    frame.to_csv(args.output/'replay_predictions.csv');(args.output/'replay_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    if not result['canonical_reload_allclose_atol_rtol_1e5']: raise RuntimeError('Canonical checkpoint reload failed')


if __name__=='__main__': main()
