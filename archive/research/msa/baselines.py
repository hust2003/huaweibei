"""Transparent regression baselines with identical local BERT and observed pooling."""
import torch
from torch import nn
from .model import MLP,masked_mean,HighAccuracyMSA


class MaskedLateFusion(nn.Module):
    def __init__(self,cfg,*,checkpoint_state=None):
        super().__init__(); self.cfg=dict(cfg); self.text_backend=cfg.get('text_backend','bert')
        self.bert=None; self.token_embed=None
        self.text_only=cfg.get('model_family')=='text_only'
        d=int(cfg.get('d_model',256)); drop=float(cfg.get('dropout',.25))
        if self.text_backend=='bert':
            from transformers import AutoConfig,AutoModel
            hf_cfg=AutoConfig.from_pretrained(cfg['text_model'],local_files_only=True)
            self.bert=(AutoModel.from_config(hf_cfg) if checkpoint_state is not None else
                       AutoModel.from_pretrained(cfg['text_model'],config=hf_cfg,local_files_only=True))
            hidden=hf_cfg.hidden_size
            if cfg.get('gradient_checkpointing',True):
                self.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            freeze_n=int(cfg.get('freeze_text_layers',0))
            if freeze_n>0:
                for p in self.bert.embeddings.parameters(): p.requires_grad=False
                for layer in self.bert.encoder.layer[:freeze_n]:
                    for p in layer.parameters(): p.requires_grad=False
        elif self.text_backend=='token_embedding':
            hidden=int(cfg.get('token_embedding_dim',128))
            self.token_embed=nn.Embedding(int(cfg.get('token_vocab_size',30522)),hidden,padding_idx=0)
        else: raise ValueError('Formal baselines require online local BERT; token embedding only for checks')
        self.text_proj=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,d),nn.GELU(),nn.Dropout(drop))
        if not self.text_only:
            self.audio_proj=nn.Sequential(nn.LayerNorm(cfg['audio_dim']),nn.Linear(cfg['audio_dim'],d),nn.GELU(),nn.Dropout(drop))
            self.vision_proj=nn.Sequential(nn.LayerNorm(cfg['vision_dim']),nn.Linear(cfg['vision_dim'],d),nn.GELU(),nn.Dropout(drop))
        self.fusion=MLP(d+1 if self.text_only else 3*d+3,d,drop)
        self.reg=nn.Linear(d,1)
        if checkpoint_state is not None: self.load_state_dict(checkpoint_state,strict=True)

    def forward(self,batch):
        valid=batch['content_mask']; denom=valid.sum(1).clamp_min(1)
        names=['text'] if self.text_only else ['text','audio','vision']
        values={'text':self.text_proj(HighAccuracyMSA._text(self,batch))}
        if not self.text_only:
            values.update(audio=self.audio_proj(batch['audio']),vision=self.vision_proj(batch['vision']))
        masks={m:valid & batch[f'obs_{m}'] for m in names}
        pooled=[masked_mean(values[m],masks[m]) for m in names]
        availability=torch.stack([masks[m].sum(1)/denom for m in names],1)
        z=self.fusion(torch.cat([*pooled,availability],1))
        reg=float(self.cfg.get('output_range',3.))*torch.tanh(self.reg(z).squeeze(-1))
        # Auxiliary three-way probabilities are derived from regression, never selected.
        logits=torch.stack([-reg/.55,1.3-reg.abs()/.55,reg/.55],-1)
        return {'regression':reg,'embedding':z,'probs':torch.softmax(logits,-1),
                'availability':availability,'logits':logits}
