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
    def __init__(self,cfg,*,checkpoint_state=None):
        super().__init__(); self.cfg=cfg
        if cfg.get('imputation_objective','heteroscedastic_nll') not in ('heteroscedastic_nll','unit_variance_mse'):
            raise ValueError('Unknown imputation objective')
        d=int(cfg.get('d_model',256)); drop=float(cfg.get('dropout',.25)); self.d=d
        self.text_backend=cfg.get('text_backend','bert')
        self.bert=None; self.token_embed=None
        if self.text_backend=='bert':
            from transformers import AutoConfig,AutoModel
            name=cfg.get('text_model','google-bert/bert-large-uncased')
            local_only=cfg.get('local_files_only',False)
            hf_cfg=AutoConfig.from_pretrained(name,cache_dir=cfg.get('hf_cache_dir'),local_files_only=local_only)
            # Architecture-only construction is permitted only with a state to load strictly below.
            self.bert=(AutoModel.from_config(hf_cfg) if checkpoint_state is not None else
                       AutoModel.from_pretrained(name,config=hf_cfg,cache_dir=cfg.get('hf_cache_dir'),local_files_only=local_only))
            hidden=int(hf_cfg.hidden_size)
            if cfg.get('gradient_checkpointing',True) and hasattr(self.bert,'gradient_checkpointing_enable'):
                # Frozen embeddings make reentrant checkpointing lose the upper BERT gradients.
                self.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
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
        ad=int(cfg.get('audio_dim',74)); vd=int(cfg.get('vision_dim',35))
        self.audio_proj=nn.Sequential(nn.LayerNorm(ad),nn.Linear(ad,d),nn.GELU(),nn.Dropout(drop))
        self.vision_proj=nn.Sequential(nn.LayerNorm(vd),nn.Linear(vd,d),nn.GELU(),nn.Dropout(drop))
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
        # An independently configured context version; defaults and old state keys
        # remain unchanged. Initialize after common modules to preserve common RNG.
        if cfg.get('context_completion',False):
            if cfg.get('context_information','observed') not in ('observed','zero_control'):
                raise ValueError('Unknown context information control')
            self.context_modality=nn.Parameter(torch.randn(3,d)*.02)
            self.context_attention=nn.MultiheadAttention(d,nh,dropout=drop,batch_first=True)
            self.context_to_condition=nn.ModuleDict({m:nn.Linear(d,2*d,bias=False) for m in ('text','audio','vision')})
        if checkpoint_state is not None:
            self.load_state_dict(checkpoint_state,strict=True)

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
        conditions={'text':torch.cat([za,zv],-1),'audio':torch.cat([zt,zv],-1),'vision':torch.cat([zt,za],-1)}
        if self.cfg.get('context_completion',False):
            b,l,_=ht.shape
            memory=torch.cat([zt+self.context_modality[0],za+self.context_modality[1],zv+self.context_modality[2]],1)
            observed=torch.cat([mt,ma,mv],1); empty=~observed.any(1)
            safe=observed.clone()
            if empty.any():
                safe[empty,0]=True; memory=memory.clone(); memory[empty,0]=0
            queries=torch.cat([self.pos[:,:l]+self.context_modality[i] for i in range(3)],1).expand(b,-1,-1)
            context,_=self.context_attention(queries,memory,memory,key_padding_mask=~safe,need_weights=False)
            context=context.masked_fill(empty[:,None,None],0.)
            if self.cfg.get('context_information','observed')=='zero_control': context=context*0.
            for i,m in enumerate(('text','audio','vision')):
                conditions[m]=conditions[m]+self.context_to_condition[m](context[:,i*l:(i+1)*l])
        def split(mod,x):
            q=mod(x); mean=q[...,:self.d]
            logvar=(torch.zeros_like(mean) if self.cfg.get('imputation_objective')=='unit_variance_mse'
                    else q[...,self.d:].clamp(-6,4))
            return mean,logvar
        it,lvt=split(self.imp_t,conditions['text']); ia,lva=split(self.imp_a,conditions['audio']); iv,lvv=split(self.imp_v,conditions['vision'])
        ct=torch.where(mt.unsqueeze(-1),ht,it); ca=torch.where(ma.unsqueeze(-1),ha,ia); cv=torch.where(mv.unsqueeze(-1),hv,iv)
        return (ct,ca,cv),({'text':it,'audio':ia,'vision':iv}),({'text':lvt,'audio':lva,'vision':lvv})

    def forward(self,b):
        rawt=self._text(b); xt=self.text_proj(rawt); xa=self.audio_proj(b['audio']); xv=self.vision_proj(b['vision'])
        L=xt.shape[1]; pos=self.pos[:,:L]; xt=xt+pos; xa=xa+pos; xv=xv+pos
        valid=b['content_mask']; mt=valid & b['obs_text']; ma=valid & b['obs_audio']; mv=valid & b['obs_vision']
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
        route_uncertainty=uncert if self.cfg.get('route_uncertainty',True) else torch.zeros_like(uncert)
        route_in=torch.cat([pt,pa,pv,avail,route_uncertainty],-1); router_logits=self.router(route_in)
        router=torch.softmax(router_logits,1); z=(stack*router.unsqueeze(-1)).sum(1); z=self.final(z+pf)
        logits=self.cls(z); reg=3*torch.tanh(self.reg(z).squeeze(-1)); neutral=self.neutral(z).squeeze(-1); polarity=self.polarity(z).squeeze(-1)
        pdir=torch.softmax(logits,-1); pneu=torch.sigmoid(neutral); ppos=torch.sigmoid(polarity)
        phier=torch.stack([(1-pneu)*(1-ppos),pneu,(1-pneu)*ppos],-1)
        temp=float(self.cfg.get('reg_class_temp',.55)); nb=float(self.cfg.get('neutral_bias',1.3))
        reg_logits=torch.stack([-reg/temp, nb-torch.abs(reg)/max(temp,.1), reg/temp],-1); preg=torch.softmax(reg_logits,-1)
        w=self.cfg.get('decision_weights',[.55,.30,.15]); probs=w[0]*pdir+w[1]*phier+w[2]*preg; probs=probs/probs.sum(-1,keepdim=True)
        return {'logits':logits,'probs':probs,'direct_probs':pdir,'hier_probs':phier,'reg_probs':preg,'regression':reg,
                'neutral_logit':neutral,'polarity_logit':polarity,'embedding':z,'router':router,'router_logits':router_logits,
                'availability':avail,'uncertainty':uncert,'router_uncertainty':route_uncertainty,
                'modal_latents':{'text':ht,'audio':ha,'vision':hv},
                'completed_latents':{'text':ct,'audio':ca,'vision':cv},'imputed':imputed,'impute_logvar':logvars,
                'unimodal_logits':{'text':self.uni_cls['text'](pt),'audio':self.uni_cls['audio'](pa),'vision':self.uni_cls['vision'](pv)},
                'unimodal_reg':{'text':3*torch.tanh(self.uni_reg['text'](pt).squeeze(-1)),
                                'audio':3*torch.tanh(self.uni_reg['audio'](pa).squeeze(-1)),
                                'vision':3*torch.tanh(self.uni_reg['vision'](pv).squeeze(-1))}}
