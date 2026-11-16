"""EMT-DLFR author architecture adapted to common aligned inputs and masks."""
import ast
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence,pad_sequence
from .external_baselines import LocalBert,verified_provenance

ROOT=Path(__file__).resolve().parents[2]


def emt_configuration(cfg):
    folder=ROOT/'data/external/baselines/EMT_DLFR'; provenance=verified_provenance(folder)
    tree=ast.parse((folder/'source/config/config_regression.py').read_text())
    function=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='__EMT_DLFR')
    value=next(x.value for x in function.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='tmp' for t in x.targets))
    options=ast.literal_eval(value)
    native={**options['commonParas'],**options['datasetParas'][cfg['dataset']],
            'feature_dims':[768,cfg['audio_dim'],cfg['vision_dim']],
            'seq_lens':[cfg['max_len']]*3,'language':'en','need_data_aligned':True,'fusion_method':'emt'}
    cfg.update(external_repo=provenance['repo'],external_commit=provenance['commit'],
        external_source_path=str(folder.resolve()),external_native_args=native,
        external_adapter_label='Author EMT-DLFR architecture with controlled aligned inputs; native losses/group learning rates, shared AdamW scheduler and selection',
        lr=native['learning_rate_other'],text_lr=native['learning_rate_bert'],
        external_adaptations=[
            'Local BERT-base with common full fine-tuning and non-reentrant checkpointing',
            'Pack aligned audio/video content positions, excluding CLS/SEP/padding, with explicit positive sequence lengths',
            'Keep batch dimension for native single-layer LSTM and text length at batch size one',
            'Supply unused fusion_method constructor field absent from author configuration; prediction computation unchanged',
            'Author EMT fusion, SimSiam attraction, reconstruction, and unbounded regression head retained',
            'Native L1 clean/corrupt and attraction/reconstruction weights retained; reconstruction only on synthetic originally observed targets',
            'Author recommended parameter-group rates/decays with shared AdamW rather than native Adam, common warmup-cosine and valid-MAE selection',
            'Prediction-only inference omits training projectors/reconstruction; no clean target required'])
    return cfg


class OfficialEMTAdapter(nn.Module):
    def __init__(self,cfg,*,checkpoint_state=None):
        super().__init__(); self.cfg=dict(cfg)
        if 'external_native_args' not in self.cfg: emt_configuration(self.cfg)
        if verified_provenance(Path(self.cfg['external_source_path']))['commit']!=self.cfg['external_commit']:
            raise RuntimeError('EMT source commit differs from checkpoint configuration')
        source=Path(self.cfg['external_source_path'])/'source'
        if 'models' in sys.modules:
            loaded=getattr(sys.modules['models'],'__file__',None)
            if loaded and not Path(loaded).resolve().is_relative_to(source.resolve()):
                raise RuntimeError('Different author model packages require separate processes')
        sys.path[:0]=[str(source),str(ROOT/'data/external/tools/python')]
        module=importlib.import_module('models.missingTask.EMT_DLFR')
        module.BertTextEncoder=lambda **kwargs:LocalBert(self.cfg,checkpoint_state is not None)
        original=module.AuViSubNet
        class SafeAuVi(original):
            def forward(self,x,lengths,return_temporal=False):
                packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
                states,final=self.rnn(packed)
                utterance=self.linear_1(self.dropout(final[0][-1]))
                if not return_temporal: return utterance
                sequence,_=pad_packed_sequence(states,batch_first=True)
                return self.linear_1(sequence),utterance
        module.AuViSubNet=SafeAuVi
        self.core=module.EMT_DLFR(SimpleNamespace(**self.cfg['external_native_args']))
        if checkpoint_state is not None: self.load_state_dict(checkpoint_state,strict=True)

    @property
    def bert(self): return self.core.text_model.model

    @staticmethod
    def packed(batch,name):
        rows=[]; masks=batch['content_mask']; lengths=masks.sum(1).long()
        if (lengths<=0).any(): raise RuntimeError('EMT aligned adapter requires at least one content position')
        for i in range(len(lengths)): rows.append(batch[name][i][masks[i]])
        return pad_sequence(rows,batch_first=True),lengths

    def view(self,batch,missing):
        audio,lengths=self.packed(batch,'audio'); vision,_=self.packed(batch,'vision')
        return self.core.forward_once(batch['text_bert'],lengths,audio,lengths,vision,lengths,missing)

    def predict_only(self,batch):
        audio,lengths=self.packed(batch,'audio'); video,_=self.packed(batch,'vision')
        text=self.core.text_model(batch['text_bert']); text_utt,text=text[:,0],text[:,1:]
        audio,audio_utt=self.core.audio_model(audio,lengths,return_temporal=True)
        video,video_utt=self.core.video_model(video,lengths,return_temporal=True)
        global_tokens=torch.stack([self.core.proj_text(text_utt),self.core.proj_audio(audio_utt),self.core.proj_video(video_utt)],1)
        modalities=[self.core.proj_text(text),self.core.proj_audio(audio),self.core.proj_video(video)]
        masks=[torch.arange(x.shape[1],device=lengths.device)[None,:]<lengths[:,None] for x in modalities]
        global_tokens,_=self.core.fusion(global_tokens,modalities,masks)
        fused=torch.cat([text_utt,audio_utt,video_utt,global_tokens.flatten(1)],-1)
        fused=self.core.post_fusion_dropout(fused)
        fused=F.relu(self.core.post_fusion_layer_1(fused),inplace=False)
        fused=F.relu(self.core.post_fusion_layer_2(fused),inplace=False)
        return self.core.post_fusion_layer_3(fused).squeeze(-1)

    def forward(self,batch):
        reg=self.predict_only(batch); logits=torch.stack([-reg/.55,1.3-reg.abs()/.55,reg/.55],-1)
        return {'regression':reg,'probs':torch.softmax(logits,-1),'embedding':reg[:,None]}

    def paired_loss(self,clean,corrupt,cfg):
        complete=self.view(clean,False); missing=self.view(corrupt,True)
        lc=F.l1_loss(complete['pred'].squeeze(-1),clean['regression'])
        lm=F.l1_loss(missing['pred_m'].squeeze(-1),clean['regression'])
        attraction=lc.new_zeros(())
        for name in ['gmc_tokens','text','audio','video']:
            attraction-=.5*(F.cosine_similarity(missing[f'p_{name}_m'],complete[f'z_{name}'],dim=1).mean()+
                             F.cosine_similarity(complete[f'p_{name}'],missing[f'z_{name}_m'],dim=1).mean())
        terms=[]
        for modality,alias in [('text','text'),('audio','audio'),('vision','video')]:
            if modality=='text':
                target=complete['text_for_recon']; mask=corrupt['synthetic_missing_text'][:,1:]
            else:
                target,_=self.packed(clean,modality)
                mask,_=self.packed({**clean,modality:corrupt[f'synthetic_missing_{modality}'].unsqueeze(-1)},modality)
                mask=mask.squeeze(-1)
            predicted=missing[f'{alias}_recon']
            if predicted.shape!=target.shape or mask.shape!=target.shape[:2]: raise RuntimeError('EMT reconstruction alignment mismatch')
            terms.append(F.smooth_l1_loss(predicted,target,reduction='none').mean(-1)[mask].mean() if mask.any() else lm.new_zeros(()))
        reconstruction=torch.stack(terms).sum()
        native=self.cfg['external_native_args']
        loss=lm+native['loss_attra_weight']*(attraction+lc)+native['loss_recon_weight']*reconstruction
        return loss,{'clean':float(lc.detach()),'corrupt':float(lm.detach()),
                     'native_attraction':float(attraction.detach()),'native_reconstruction':float(reconstruction.detach())}

    def optimizer_groups(self,cfg):
        native=self.cfg['external_native_args']; decay=[]; no_decay=[]
        for name,p in self.bert.named_parameters():
            (no_decay if 'bias' in name or 'LayerNorm.weight' in name else decay).append(p)
        bert_ids={id(p) for p in self.bert.parameters()}
        audio=list(self.core.audio_model.parameters()); video=list(self.core.video_model.parameters())
        excluded=bert_ids|{id(p) for p in audio+video}
        rest=[p for p in self.parameters() if id(p) not in excluded]
        return [
            {'params':decay,'lr':native['learning_rate_bert'],'weight_decay':native['weight_decay_bert']},
            {'params':no_decay,'lr':native['learning_rate_bert'],'weight_decay':0.},
            {'params':audio,'lr':native['learning_rate_audio'],'weight_decay':native['weight_decay_audio']},
            {'params':video,'lr':native['learning_rate_video'],'weight_decay':native['weight_decay_video']},
            {'params':rest,'lr':native['learning_rate_other'],'weight_decay':native['weight_decay_other']}]
