"""Controlled adapters around pinned author modules; no vendor trainer execution."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]


def verified_provenance(directory):
    record=json.loads((directory/'provenance.json').read_text())
    source=(directory/'source').resolve()
    files=record.get('files',record.get('source_files'))
    if not files: raise RuntimeError('External source manifest has no file records')
    for item in files:
        path=(source/item['path']).resolve()
        if not path.is_relative_to(source) or path.stat().st_size!=item['bytes']:
            raise RuntimeError('Pinned external source path/size changed')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError(f'Pinned author source changed: {path}')
    return record


def tfr_configuration(cfg):
    directory=ROOT/'data/external/baselines/TFRNet'
    provenance=verified_provenance(directory)
    tree=ast.parse((directory/'source/config/config_regression.py').read_text())
    function=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='__TFR_Net')
    value=next(x.value for x in function.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='tmp' for t in x.targets))
    params=ast.literal_eval(value)
    dataset=cfg['dataset'] if cfg['dataset'] in params['datasetParas'] else 'mosi'
    native={**params['commonParas'],**params['datasetParas'][dataset],
        'feature_dims':[768,cfg['audio_dim'],cfg['vision_dim']],
        'seq_lens':[cfg['max_len']]*3,'language':'en','device':'cpu',
        'need_data_aligned':True,'recloss_type':'SmoothL1Loss','weight_sim_loss':0.}
    cfg.update(external_repo=provenance['repo'],external_commit=provenance['commit'],
        external_source_path=str(directory.resolve()),external_native_args=native,
        external_adapter_label='Author TFR-Net architecture, controlled aligned-feature/common-BERT protocol; not native-paper score reproduction',
        external_adaptations=[
            'Local original BERT-base with common full fine-tuning and non-reentrant gradient checkpointing',
            'Official alignment/generator/fusion modules and native L1 prediction loss retained',
            'Use paper SmoothL1 reconstruction: vendor combine default references absent weight_sim_loss key; no CMD term',
            'Reconstruction target mask restricted to artificial missing AND original observed content; structural attention mask retained for native GRU lengths',
            'Common paired clean/corrupt supervision, mask traces, optimizer budget and clean-valid-MAE selection; vendor trainer never invoked',
            'One-BERT prediction-only inference; native pair forward used for training reconstruction',
            'Legacy positional range caches allocated outside PyTorch InferenceMode, preserving values when switching eval to train',
            'MOSI architectural defaults transferred to MOSEI if used; this transfer must be validated independently'])
    return cfg


class LocalBert(nn.Module):
    def __init__(self,cfg,architecture_only):
        super().__init__()
        from transformers import AutoConfig,AutoModel
        config=AutoConfig.from_pretrained(cfg['text_model'],local_files_only=True)
        self.model=(AutoModel.from_config(config) if architecture_only else
                    AutoModel.from_pretrained(cfg['text_model'],config=config,local_files_only=True))
        if cfg.get('gradient_checkpointing',True):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    def forward(self,text):
        return self.model(input_ids=text[:,0].long(),attention_mask=text[:,1].long(),
                          token_type_ids=text[:,2].long()).last_hidden_state


class OfficialTFRAdapter(nn.Module):
    def __init__(self,cfg,*,checkpoint_state=None):
        super().__init__(); self.cfg=dict(cfg)
        if 'external_native_args' not in self.cfg: tfr_configuration(self.cfg)
        if verified_provenance(Path(self.cfg['external_source_path']))['commit']!=self.cfg['external_commit']:
            raise RuntimeError('TFR source commit differs from checkpoint configuration')
        source=Path(self.cfg['external_source_path'])/'source'
        if 'models' in sys.modules:
            loaded=getattr(sys.modules['models'],'__file__',None)
            if loaded and not Path(loaded).resolve().is_relative_to(source.resolve()):
                raise RuntimeError('Different author model packages must run in separate processes')
        sys.path.insert(0,str(source))
        module=importlib.import_module('models.missingTask.TFR_NET.model')
        positions=importlib.import_module('models.subNets.transformers_encoder.position_embedding')
        if not getattr(positions.make_positions,'_normal_cache_wrapper',False):
            original=positions.make_positions
            def safe_positions(tensor,padding_idx,left_pad):
                # Fairseq-era global buffers must stay normal tensors if inference
                # happens before a training/gradient diagnostic in the same process.
                with torch.inference_mode(False):
                    for key,value in list(vars(safe_positions).items()):
                        if key.startswith('range_buf_') and torch.is_tensor(value) and torch.is_inference(value):
                            setattr(safe_positions,key,value.clone())
                    return original(tensor,padding_idx,left_pad)
            safe_positions._normal_cache_wrapper=True
            positions.make_positions=safe_positions
        module.BertTextEncoder=lambda **kwargs:LocalBert(self.cfg,checkpoint_state is not None)
        self.core=module.TFR_NET(SimpleNamespace(**self.cfg['external_native_args']))
        # Author epsilon is a plain CPU/GPU tensor; make device movement explicit.
        eps=self.core.gen_loss.eps; del self.core.gen_loss.eps
        self.core.gen_loss.register_buffer('eps',eps)
        if checkpoint_state is not None: self.load_state_dict(checkpoint_state,strict=True)

    @property
    def bert(self): return self.core.text_model.model

    def predict_only(self,batch):
        text=self.core.text_model(batch['text_bert'])
        ht,ha,hv,*_=self.core.align_subnet(text,batch['audio'],batch['vision'])
        structural=batch['attention_mask'].float()
        return self.core.fusion_subnet((ht,structural),(ha,structural),(hv,structural)).squeeze(-1)

    def forward(self,batch):
        reg=self.predict_only(batch)
        logits=torch.stack([-reg/.55,1.3-reg.abs()/.55,reg/.55],-1)
        return {'regression':reg,'probs':torch.softmax(logits,-1),'embedding':reg[:,None]}

    def native_pair(self,clean,corrupt):
        structural=clean['attention_mask'].float()
        observed={m:structural-corrupt.get(f'synthetic_missing_{m}',torch.zeros_like(structural)).float()
                  for m in ('text','audio','vision')}
        return self.core((clean['text_bert'],corrupt['text_bert'],observed['text']),
            (clean['audio'],corrupt['audio'],structural,observed['audio']),
            (clean['vision'],corrupt['vision'],structural,observed['vision']))

    def paired_loss(self,clean,corrupt,cfg):
        # Clean reconstruction must be an exact no-target term, independent of any
        # caller carrying synthetic flags from a separate diagnostic.
        clean_only=dict(clean)
        for m in ('text','audio','vision'):
            clean_only[f'synthetic_missing_{m}']=torch.zeros_like(clean['content_mask'])
        clean_prediction,_=self.native_pair(clean,clean_only)
        missing_prediction,reconstruction=self.native_pair(clean,corrupt)
        lc=F.l1_loss(clean_prediction.squeeze(-1),clean['regression'])
        lm=F.l1_loss(missing_prediction.squeeze(-1),clean['regression'])
        total=cfg['clean_loss_weight']*lc+lm+reconstruction.squeeze()
        return total,{'clean':float(lc.detach()),'corrupt':float(lm.detach()),
                      'native_weighted_reconstruction':float(reconstruction.detach().squeeze())}
