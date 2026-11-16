"""Pinned EMOE architecture and native objectives under the shared mask protocol."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .external_baselines import LocalBert,verified_provenance

ROOT=Path(__file__).resolve().parents[2]


def emoe_configuration(cfg):
    folder=ROOT/'data/external/baselines/EMOE'; provenance=verified_provenance(folder)
    options=json.loads((folder/'source/config/config.json').read_text())
    native={**options['emoe']['commonParams'],**options['emoe']['datasetParams'][cfg['dataset']],
        'feature_dims':[768,cfg['audio_dim'],cfg['vision_dim']],
        'dataset_name':cfg['dataset'],'device':'cpu'}
    if cfg['max_len']!=50: raise ValueError('Pinned EMOE router requires a 50-position input')
    cfg.update(external_repo=provenance['repo'],external_commit=provenance['commit'],
        external_source_path=str(folder.resolve()),external_native_args=native,
        external_adapter_label='Author EMOE full-sized router/experts and native auxiliary objectives; common backbone, paired masking and validation selection',
        lr=native['learning_rate'],text_lr=native['learning_rate'],
        external_adaptations=[
            'Original full flattened-feature router retained, including its large parameter count',
            'Original local BERT-base with full fine-tuning and non-reentrant checkpointing',
            'Native L1 fused/unimodal objectives, entropy, detached error-derived router targets and unimodal distillation retained',
            'Native loss applied to clean and corrupted views with common clean/corrupt weights',
            'Common AdamW, warmup/cosine, effective batch and validation-MAE stopping replace vendor Adam/plateau and update accumulation',
            'Author 1e-4 learning rate applied to all parameters as the first validation-only candidate; equal tuning opportunities remain required',
            'Common local content masks replace input observations before the original model; native padding treatment retained',
            'Legacy position caches allocated outside InferenceMode without changing their values',
            'Vendor trainer, its per-epoch test evaluation and its checkpoint selection never executed'])
    return cfg


class OfficialEMOEAdapter(nn.Module):
    def __init__(self,cfg,*,checkpoint_state=None):
        super().__init__(); self.cfg=dict(cfg)
        if 'external_native_args' not in self.cfg: emoe_configuration(self.cfg)
        if verified_provenance(Path(self.cfg['external_source_path']))['commit']!=self.cfg['external_commit']:
            raise RuntimeError('EMOE source commit differs from checkpoint configuration')
        source=Path(self.cfg['external_source_path'])/'source'
        if 'trains' in sys.modules:
            loaded=getattr(sys.modules['trains'],'__file__',None)
            if loaded and not Path(loaded).resolve().is_relative_to(source.resolve()):
                raise RuntimeError('Different author packages require separate processes')
        sys.path[:0]=[str(source),str(ROOT/'data/external/tools/python')]
        module=importlib.import_module('trains.singleTask.model.emoe')
        positions=importlib.import_module('trains.subNets.transformers_encoder.position_embedding')
        if not getattr(positions.make_positions,'_normal_cache_wrapper',False):
            original=positions.make_positions
            def safe_positions(tensor,padding_idx,left_pad):
                with torch.inference_mode(False):
                    for key,value in list(vars(safe_positions).items()):
                        if key.startswith('range_buf_') and torch.is_tensor(value) and torch.is_inference(value):
                            setattr(safe_positions,key,value.clone())
                    return original(tensor,padding_idx,left_pad)
            safe_positions._normal_cache_wrapper=True
            positions.make_positions=safe_positions
        module.BertTextEncoder=lambda **kwargs:LocalBert(self.cfg,checkpoint_state is not None)
        self.core=module.EMOE(SimpleNamespace(**self.cfg['external_native_args']))
        if checkpoint_state is not None: self.load_state_dict(checkpoint_state,strict=True)

    @property
    def bert(self): return self.core.text_model.model

    def native(self,batch):
        return self.core(batch['text_bert'],batch['audio'],batch['vision'])

    def forward(self,batch):
        output=self.native(batch); reg=output['logits_c'].squeeze(-1)
        logits=torch.stack([-reg/.55,1.3-reg.abs()/.55,reg/.55],-1)
        return {'regression':reg,'probs':torch.softmax(logits,-1),'embedding':output['c_proj']}

    def native_loss(self,output,labels):
        y=labels[:,None]; w=output['channel_weight']
        names=['l','v','a']
        fused=F.l1_loss(output['logits_c'],y)
        unimodal=torch.stack([F.l1_loss(output['logits_'+m],y) for m in names]).mean()
        # The author orders channels as text, vision, audio, not text/audio/vision.
        error=torch.cat([(output['logits_'+m]-y).square() for m in names],-1)
        precision=1/(error+.1); target=(precision/precision.sum(-1,keepdim=True)).detach()
        similarity=(target-w).square().mean()
        safe=w.clamp_min(1e-9); entropy=3*(safe*safe.log()).sum(-1).mean()
        projected=[output[m+'_proj']*w[:,i:i+1] for i,m in enumerate(names)]
        teacher=(sum(projected) if self.core.fusion_method=='sum' else torch.cat(projected,-1)).detach()
        distillation=(F.softmax(output['c_proj'],dim=-1)-F.softmax(teacher,dim=-1)).square().mean()
        loss=fused+unimodal+.1*(entropy+.1*similarity)+.1*distillation
        return loss,{'fused':float(fused.detach()),'unimodal':float(unimodal.detach()),
            'entropy':float(entropy.detach()),'router_error_target':float(similarity.detach()),
            'distillation':float(distillation.detach())}

    def paired_loss(self,clean,corrupt,cfg):
        observed,clean_parts=self.native_loss(self.native(clean),clean['regression'])
        missing,missing_parts=self.native_loss(self.native(corrupt),clean['regression'])
        return cfg['clean_loss_weight']*observed+missing,{
            **{'clean_'+k:v for k,v in clean_parts.items()},
            **{'corrupt_'+k:v for k,v in missing_parts.items()}}
