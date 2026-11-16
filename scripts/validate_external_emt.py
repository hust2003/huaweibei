"""Native-loss, prediction-equivalence and checkpoint checks for EMT-DLFR adapter."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import torch
from msa.data import AlignedDataset,collate_batch
from msa.external_emt import emt_configuration
from msa.factory import build_model
from msa.checkpoint import save_research_checkpoint,load_research_checkpoint
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    cfg.update(model_family='official_emt',model_id='EMT',dataset='mosi',audio_dim=5,vision_dim=20,max_len=50)
    cfg=emt_configuration(cfg); model=build_model(cfg).cuda().eval()
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train')
    batch=collate_batch([ds[i] for i in [1,2,3]])
    corruption=apply_fixed_missing(batch,mask_seed=5,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(corruption,torch.device('cuda'))
    with torch.inference_mode():
        pred=model(corrupt)['regression']; native=model.view(corrupt,True)['pred_m'].squeeze(-1)
        delta=float((pred-native).abs().max()); assert delta<1e-6,delta
        single={k:v[:1] if torch.is_tensor(v) or isinstance(v,list) else v for k,v in corrupt.items()}
        one=model(single)['regression']; assert one.shape==(1,)
        batch_delta=float((pred[:1]-one).abs().max()); assert batch_delta<1e-5,batch_delta
        whole=move_to_device(apply_fixed_missing(batch,mask_seed=4,fixed_pattern='TAV',fixed_rate=1.,synchronous_prob=1.),torch.device('cuda'))
        assert torch.isfinite(model(whole)['regression']).all()
    groups=model.optimizer_groups(cfg); parameters=[id(p) for g in groups for p in g['params']]
    assert len(parameters)==len(set(parameters)) and set(parameters)=={id(p) for p in model.parameters() if p.requires_grad}
    model.train()
    with torch.amp.autocast('cuda',dtype=torch.float16): loss,parts=model.paired_loss(clean,corrupt,cfg)
    assert torch.isfinite(loss); (128*loss).backward(); gradients={}
    for name in ['core.text_model.model.embeddings.word_embeddings.weight','core.recon_text.weight',
                 'core.audio_model.rnn.weight_ih_l0','core.gmc_tokens_predictor.net.0.weight']:
        value=dict(model.named_parameters())[name].grad
        assert value is not None and torch.isfinite(value).all() and value.abs().sum()>0,name
        gradients[name]=float(value.float().norm()/128)
    model.eval(); model.zero_grad(set_to_none=True)
    with torch.inference_mode(): before=model(corrupt)['regression'].cpu()
    path=args.output/'emt_roundtrip.pt'; save_research_checkpoint(model,path,{'epoch':0},compact=True)
    del model; torch.cuda.empty_cache()
    restored,payload=load_research_checkpoint(path,'cuda')
    state=restored.state_dict()
    for key,value in payload['state_dict'].items(): assert torch.equal(value,state[key].cpu()),key
    with torch.inference_mode(): after=restored(corrupt)['regression'].cpu()
    replay_delta=float((before-after).abs().max()); assert replay_delta<1e-5,replay_delta
    report={'passed':True,'prediction_only_matches_native_max_delta':delta,
            'prediction_batch_size_one_max_delta':batch_delta,'empty_observation_finite':True,
            'optimizer_groups_cover_every_parameter_once':True,'gradient_norms':gradients,
            'loss_components':parts,'checkpoint_state_bitwise_equal':True,
            'checkpoint_prediction_max_delta':replay_delta,'optimizer_updates':0,'test_evaluated':False}
    (args.output/'checks.json').write_text(json.dumps(report,indent=2)); (args.output/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
