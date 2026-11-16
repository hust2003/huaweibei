from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x,mask):
    w=mask.float().unsqueeze(-1); return (x*w).sum(1)/w.sum(1).clamp_min(1.)

class SafeTransformer(nn.Module):
    def __init__(self,d,nhead,layers,dropout):
        super().__init__()
        layer=nn.TransformerEncoderLayer(d,nhead,4*d,dropout,activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,layers); self.norm=nn.LayerNorm(d)
    def forward(self,x,mask):
        safe=mask.clone(); empty=~safe.any(1)
        if empty.any(): safe[empty,0]=True
        y=self.enc(x,src_key_padding_mask=~safe)
        return self.norm(y)

class MLP(nn.Module):
    def __init__(self,din,dout,drop=.2):
        super().__init__(); self.net=nn.Sequential(nn.Linear(din,max(dout,din//2)),nn.GELU(),nn.Dropout(drop),nn.Linear(max(dout,din//2),dout))
    def forward(self,x): return self.net(x)

class HighAccuracyMSA(nn.Module):
    """Missing-aware multimodal network inspired by HME/CMAD/TMDC/EMOE ideas.

    Self-contained implementation: pretrained language encoder + modality encoders +
    latent complementation + uncertainty-aware 7-expert MoE + direct/hierarchical/regression heads.
    External repositories are optional baselines, not required by this class.
    """
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg
        d=int(cfg.get('d_model',256)); drop=float(cfg.get('dropout',.25)); self.d=d
        self.text_backend=cfg.get('text_backend','bert')
        self.bert=None; self.token_embed=None
        if self.text_backend=='bert':
            from transformers import AutoConfig,AutoModel
            name=cfg.get('text_model','google-bert/bert-large-uncased')
            local_only=cfg.get('local_files_only',False)
            hf_cfg=AutoConfig.from_pretrained(name,cache_dir=cfg.get('hf_cache_dir'),local_files_only=local_only)
            # Weights live in competition checkpoints; do not download BERT pretrained files.
            self.bert=AutoModel.from_config(hf_cfg)
            hidden=int(hf_cfg.hidden_size)
            if cfg.get('gradient_checkpointing',True) and hasattr(self.bert,'gradient_checkpointing_enable'):
                self.bert.gradient_checkpointing_enable()
            freeze_n=int(cfg.get('freeze_text_layers',0))
            if freeze_n>0:
                # BERT-like models
                if hasattr(self.bert,'embeddings'):
                    for p in self.bert.embeddings.parameters(): p.requires_grad=False
                enc=getattr(self.bert,'encoder',None)
                if enc is not None and hasattr(enc,'layer'):
                    for layer in enc.layer[:freeze_n]:
                        for p in layer.parameters(): p.requires_grad=False
        elif self.text_backend=='token_embedding':
            # Offline smoke-test backend: exercises the same text_bert interface without downloading weights.
            # Never use this backend for formal competition results.
            hidden=int(cfg.get('token_embedding_dim',128))
            self.token_embed=nn.Embedding(int(cfg.get('token_vocab_size',30522)),hidden,padding_idx=0)
        else:
            hidden=int(cfg.get('precomputed_text_dim',768))
        self.text_proj=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,d),nn.GELU(),nn.Dropout(drop))
        self.audio_proj=nn.Sequential(nn.LayerNorm(74),nn.Linear(74,d),nn.GELU(),nn.Dropout(drop))
        self.vision_proj=nn.Sequential(nn.LayerNorm(35),nn.Linear(35,d),nn.GELU(),nn.Dropout(drop))
        max_len=int(cfg.get('max_len',50)); self.pos=nn.Parameter(torch.randn(1,max_len,d)*.02)
        nh=int(cfg.get('nhead',8)); nl=int(cfg.get('modality_layers',2)); fl=int(cfg.get('fusion_layers',2))
        self.enc_t=SafeTransformer(d,nh,nl,drop); self.enc_a=SafeTransformer(d,nh,nl,drop); self.enc_v=SafeTransformer(d,nh,nl,drop)
        # Cross-modal latent complementation: other two modalities -> missing modality mean/logvar
        self.imp_t=MLP(2*d,2*d,drop); self.imp_a=MLP(2*d,2*d,drop); self.imp_v=MLP(2*d,2*d,drop)
        self.fuse_in=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Dropout(drop))
        self.fuse_enc=SafeTransformer(d,nh,fl,drop)
        # Seven experts: T,A,V,TA,TV,AV,TAV(+temporal fused)
        self.experts=nn.ModuleDict({
            'T':MLP(d,d,drop),'A':MLP(d,d,drop),'V':MLP(d,d,drop),
            'TA':MLP(2*d,d,drop),'TV':MLP(2*d,d,drop),'AV':MLP(2*d,d,drop),
            'TAV':MLP(4*d,d,drop)})
        self.expert_names=['T','A','V','TA','TV','AV','TAV']
        self.router=nn.Sequential(nn.LayerNorm(3*d+6),nn.Linear(3*d+6,d),nn.GELU(),nn.Dropout(drop),nn.Linear(d,7))
        self.final=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Dropout(drop))
        self.cls=nn.Linear(d,3); self.reg=nn.Linear(d,1); self.neutral=nn.Linear(d,1); self.polarity=nn.Linear(d,1)
        self.uni_cls=nn.ModuleDict({m:nn.Linear(d,3) for m in ('text','audio','vision')})
        self.uni_reg=nn.ModuleDict({m:nn.Linear(d,1) for m in ('text','audio','vision')})

    def _text(self,b):
        if self.text_backend=='precomputed':
            if 'text' not in b: raise KeyError("precomputed text requested but 'text' missing")
            return b['text']
        tb=b['text_bert']; ids=tb[:,0].long(); att=tb[:,1].long(); types=tb[:,2].long()
        if self.text_backend=='token_embedding':
            return self.token_embed(ids)
        kw={'input_ids':ids,'attention_mask':att}
        # BERT accepts token_type_ids; some other models may not
        try: return self.bert(**kw,token_type_ids=types).last_hidden_state
        except TypeError: return self.bert(**kw).last_hidden_state

    def _impute(self,ht,ha,hv,mt,ma,mv):
        zt=ht*mt.float().unsqueeze(-1); za=ha*ma.float().unsqueeze(-1); zv=hv*mv.float().unsqueeze(-1)
        def split(mod,x):
            q=mod(x); return q[...,:self.d], q[...,self.d:].clamp(-6,4)
        it,lvt=split(self.imp_t,torch.cat([za,zv],-1)); ia,lva=split(self.imp_a,torch.cat([zt,zv],-1)); iv,lvv=split(self.imp_v,torch.cat([zt,za],-1))
        ct=torch.where(mt.unsqueeze(-1),ht,it); ca=torch.where(ma.unsqueeze(-1),ha,ia); cv=torch.where(mv.unsqueeze(-1),hv,iv)
        return (ct,ca,cv),({'text':it,'audio':ia,'vision':iv}),({'text':lvt,'audio':lva,'vision':lvv})

    def forward(self,b):
        rawt=self._text(b); xt=self.text_proj(rawt); xa=self.audio_proj(b['audio']); xv=self.vision_proj(b['vision'])
        L=xt.shape[1]; pos=self.pos[:,:L]; xt=xt+pos; xa=xa+pos; xv=xv+pos
        valid=b['valid_mask']; mt=valid & b['obs_text']; ma=valid & b['obs_audio']; mv=valid & b['obs_vision']
        ht=self.enc_t(xt,mt); ha=self.enc_a(xa,ma); hv=self.enc_v(xv,mv)
        (ct,ca,cv),imputed,logvars=self._impute(ht,ha,hv,mt,ma,mv)
        hf=self.fuse_in(torch.cat([ct,ca,cv],-1)); hf=self.fuse_enc(hf,valid)
        pt=masked_mean(ct,valid); pa=masked_mean(ca,valid); pv=masked_mean(cv,valid); pf=masked_mean(hf,valid)
        denom=valid.float().sum(1).clamp_min(1.)
        avail=torch.stack([mt.float().sum(1)/denom,ma.float().sum(1)/denom,mv.float().sum(1)/denom],1)
        # mean imputation uncertainty on valid missing positions; zero when fully observed
        us=[]
        for m,mask,lv in [('text',mt,logvars['text']),('audio',ma,logvars['audio']),('vision',mv,logvars['vision'])]:
            miss=valid & ~mask; var=torch.exp(lv).mean(-1)
            u=(var*miss.float()).sum(1)/miss.float().sum(1).clamp_min(1.); us.append(u)
        uncert=torch.stack(us,1)
        expvec=[self.experts['T'](pt),self.experts['A'](pa),self.experts['V'](pv),
                self.experts['TA'](torch.cat([pt,pa],-1)),self.experts['TV'](torch.cat([pt,pv],-1)),
                self.experts['AV'](torch.cat([pa,pv],-1)),self.experts['TAV'](torch.cat([pt,pa,pv,pf],-1))]
        stack=torch.stack(expvec,1)
        route_in=torch.cat([pt,pa,pv,avail,uncert],-1); router_logits=self.router(route_in)
        router=torch.softmax(router_logits,1); z=(stack*router.unsqueeze(-1)).sum(1); z=self.final(z+pf)
        logits=self.cls(z); reg=3*torch.tanh(self.reg(z).squeeze(-1)); neutral=self.neutral(z).squeeze(-1); polarity=self.polarity(z).squeeze(-1)
        pdir=torch.softmax(logits,-1); pneu=torch.sigmoid(neutral); ppos=torch.sigmoid(polarity)
        phier=torch.stack([(1-pneu)*(1-ppos),pneu,(1-pneu)*ppos],-1)
        temp=float(self.cfg.get('reg_class_temp',.55)); nb=float(self.cfg.get('neutral_bias',1.3))
        reg_logits=torch.stack([-reg/temp, nb-torch.abs(reg)/max(temp,.1), reg/temp],-1); preg=torch.softmax(reg_logits,-1)
        w=self.cfg.get('decision_weights',[.55,.30,.15]); probs=w[0]*pdir+w[1]*phier+w[2]*preg; probs=probs/probs.sum(-1,keepdim=True)
        return {'logits':logits,'probs':probs,'direct_probs':pdir,'hier_probs':phier,'reg_probs':preg,'regression':reg,
                'neutral_logit':neutral,'polarity_logit':polarity,'embedding':z,'router':router,'router_logits':router_logits,
                'availability':avail,'uncertainty':uncert,'modal_latents':{'text':ht,'audio':ha,'vision':hv},
                'completed_latents':{'text':ct,'audio':ca,'vision':cv},'imputed':imputed,'impute_logvar':logvars,
                'unimodal_logits':{'text':self.uni_cls['text'](pt),'audio':self.uni_cls['audio'](pa),'vision':self.uni_cls['vision'](pv)},
                'unimodal_reg':{'text':3*torch.tanh(self.uni_reg['text'](pt).squeeze(-1)),
                                'audio':3*torch.tanh(self.uni_reg['audio'](pa).squeeze(-1)),
                                'vision':3*torch.tanh(self.uni_reg['vision'](pv).squeeze(-1))}}
