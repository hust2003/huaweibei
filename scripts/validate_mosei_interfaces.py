"""Real MOSEI shape, observed-only masking, native-loss and reload checks."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts')]
import torch
from msa.data import AlignedDataset,collate_batch
from msa.external_emt import emt_configuration
from msa.factory import build_model
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device
import train_publication as training


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    train=AlignedDataset(ROOT/'data/public/mosei/aligned_50.pkl','train')
    assert len(train)==16326 and train.d['audio'].shape[1:]==(50,74) and train.d['vision'].shape[1:]==(50,35)
    batch=collate_batch([train[i] for i in [1,2,3]])
    missing=apply_fixed_missing(batch,mask_seed=77,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    for m in ['text','audio','vision']:
        assert torch.equal(missing['synthetic_missing_'+m],missing['requested_missing_'+m]&batch['original_obs_'+m]&batch['content_mask'])
    clean=move_to_device(batch,torch.device('cuda'));corrupt=move_to_device(missing,torch.device('cuda'));reports=[]
    for name in ['LF','P0','B0','EMT']:
        torch.manual_seed(171);torch.cuda.manual_seed_all(171)
        options=SimpleNamespace(protocol=ROOT/'research/configs/publication_v1.json',model=name if name!='EMT' else 'P0',dataset='mosei',seed=171)
        cfg=training.configuration(options,train)
        if name=='EMT':
            cfg.update(model_id='EMT',model_family='official_emt',ablation='EMT',w_consistency=0.,w_impute=0.)
            cfg=emt_configuration(cfg)
        model=build_model(cfg).cuda().train()
        with torch.amp.autocast('cuda',dtype=torch.float16):
            loss,parts=model.paired_loss(clean,corrupt,cfg) if name=='EMT' else training.paired_objective(model,clean,corrupt,cfg)
        assert torch.isfinite(loss),(name,parts);(128*loss).backward()
        gradient=model.bert.embeddings.word_embeddings.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum()>0,name
        gradnorm=float(gradient.float().norm());model.zero_grad(set_to_none=True);model.eval()
        with torch.inference_mode(): before=model(corrupt)['regression'].cpu()
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        replay_cfg=dict(cfg,gradient_checkpointing=False)
        restored=build_model(replay_cfg,checkpoint_state=state).cuda().eval()
        assert all(torch.equal(v,restored.state_dict()[k].cpu()) for k,v in state.items())
        with torch.inference_mode(): after=restored(corrupt)['regression'].cpu()
        delta=float((before-after).abs().max());assert torch.allclose(before,after,atol=1e-5,rtol=1e-5),(name,delta)
        report={'model_id':name,'audio_dim':74,'vision_dim':35,'real_bert_scaled_gradient_norm':gradnorm,
            'loss':float(loss.detach()),'loss_components':parts,'state_bitwise_reloaded':True,
            'prediction_reload_max_delta':delta,'parameters':sum(p.numel() for p in model.parameters()),
            'optimizer_updates':0,'test_evaluated':False,'passed':True}
        reports.append(report);(args.output/'checks.json').write_text(json.dumps(reports,indent=2));print(json.dumps(report),flush=True)
        del model,restored,state,loss;gc.collect();torch.cuda.empty_cache()
    print('All four real MOSEI model interfaces passed; no training or test predictions used.',flush=True)


if __name__=='__main__':main()
