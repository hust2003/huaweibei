"""Author MulT fusion with the shared local, trainable English BERT encoder."""
import ast
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .external_baselines import LocalBert,verified_provenance

ROOT=Path(__file__).resolve().parents[2]


def mult_configuration(cfg):
    folder=ROOT/'data/external/baselines/MulT'; provenance=verified_provenance(folder)
    tree=ast.parse((folder/'source/main.py').read_text()); defaults={}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or node.func.attr!='add_argument': continue
        flags=[ast.literal_eval(x) for x in node.args if isinstance(x,ast.Constant)]
        value=next((x.value for x in node.keywords if x.arg=='default'),None)
        if value is not None:
            for flag in flags: defaults[flag.lstrip('-')]=ast.literal_eval(value)
    native={key:defaults[key] for key in ['num_heads','attn_dropout','attn_dropout_a','attn_dropout_v',
        'relu_dropout','res_dropout','out_dropout','embed_dropout']}
    native.update(layers=defaults['nlevels'],orig_d_l=768,orig_d_a=cfg['audio_dim'],orig_d_v=cfg['vision_dim'],
        output_dim=1,lonly=True,aonly=True,vonly=True,attn_mask=True)
    cfg.update(external_repo=provenance['repo'],external_commit=provenance['commit'],
        external_source_path=str(folder.resolve()),external_native_args=native,
        lr=defaults['lr'],
        external_adapter_label='Pinned author MulT fusion, common BERT-base replacing original static word features; common missing augmentation/selection',
        external_adaptations=[
            'Original fixed 30-dimensional streams, five heads/layers, six directional cross-modal transformers and three memories retained',
            'Shared local fully trainable BERT-base replaces original static word embeddings; text LR follows the common text first candidate',
            'Author main.py defaults form the first fusion hyperparameter candidate; author README identifies them as MOSEI defaults, not tuned MOSI settings',
            'Native L1 regression on clean/corrupt views with common paired weights, masks, budget and validation-only selection',
            'Common AdamW and warmup/cosine replace author Adam/plateau; no author trainer or per-epoch test computation',
            'Author internal padding/last-time-position treatment retained, not silently replaced by a new masked-attention architecture',
            'Old position range caches allocated outside InferenceMode without changing values'])
    return cfg


class OfficialMulTAdapter(nn.Module):
    def __init__(self,cfg,*,checkpoint_state=None):
        super().__init__(); self.cfg=dict(cfg)
        if 'external_native_args' not in self.cfg: mult_configuration(self.cfg)
        if verified_provenance(Path(self.cfg['external_source_path']))['commit']!=self.cfg['external_commit']:
            raise RuntimeError('MulT source commit differs from checkpoint')
        source=Path(self.cfg['external_source_path'])/'source'
        for key in ['modules','src']:
            if key in sys.modules:
                loaded=getattr(sys.modules[key],'__file__',None)
                paths=getattr(sys.modules[key],'__path__',[])
                if (loaded and not Path(loaded).resolve().is_relative_to(source.resolve())) or any(not Path(p).resolve().is_relative_to(source.resolve()) for p in paths):
                    raise RuntimeError('Author packages must run in separate processes')
        sys.path.insert(0,str(source))
        module=importlib.import_module('src.models'); positions=importlib.import_module('modules.position_embedding')
        if not getattr(positions.make_positions,'_normal_cache_wrapper',False):
            original=positions.make_positions
            def safe_positions(tensor,padding_idx,left_pad):
                with torch.inference_mode(False):
                    for key,value in list(vars(safe_positions).items()):
                        if key.startswith('range_buf_') and torch.is_tensor(value) and torch.is_inference(value):
                            setattr(safe_positions,key,value.clone())
                    # Old author code uses positions.view(-1); modern clone
                    # preserves non-contiguous strides. Copy layout, not values.
                    return original(tensor,padding_idx,left_pad).contiguous()
            safe_positions._normal_cache_wrapper=True; positions.make_positions=safe_positions
        self.text_model=LocalBert(self.cfg,checkpoint_state is not None)
        self.core=module.MULTModel(SimpleNamespace(**self.cfg['external_native_args']))
        if checkpoint_state is not None: self.load_state_dict(checkpoint_state,strict=True)

    @property
    def bert(self): return self.text_model.model

    def native(self,batch):
        return self.core(self.text_model(batch['text_bert']),batch['audio'],batch['vision'])

    def forward(self,batch):
        reg,embedding=self.native(batch); reg=reg.squeeze(-1)
        logits=torch.stack([-reg/.55,1.3-reg.abs()/.55,reg/.55],-1)
        return {'regression':reg,'probs':torch.softmax(logits,-1),'embedding':embedding}

    def paired_loss(self,clean,corrupt,cfg):
        lc=F.l1_loss(self(clean)['regression'],clean['regression'])
        lm=F.l1_loss(self(corrupt)['regression'],clean['regression'])
        return cfg['clean_loss_weight']*lc+lm,{'clean_native_l1':float(lc.detach()),'corrupt_native_l1':float(lm.detach())}
