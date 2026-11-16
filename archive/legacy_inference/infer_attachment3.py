from __future__ import annotations
import argparse,sys,json,gc
from pathlib import Path
import pandas as pd,torch
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT))
from src.data import list_pkls,load_single_sample,infer_content_mask
from src.checkpoint import load_model
from src.utils import get_device,move_to_device
from src.ensemble import combine_prediction_frames,apply_class_calibration,apply_reg_calibration

@torch.no_grad()
def predict_folder(ckpt,folder,device):
    model,_=load_model(ckpt,device); rows=[]
    for p in list_pkls(folder):
        raw=load_single_sample(p)
        valid=raw['valid_mask'][0].bool()
        content=torch.from_numpy(infer_content_mask(raw['text_bert'][0].numpy() if raw.get('text_bert') is not None else None, valid.numpy())).bool()
        denom=max(1,int(content.sum()))
        miss_t=int((content & ~raw['obs_text'][0].bool()).sum())
        miss_a=int((content & ~raw['obs_audio'][0].bool()).sum())
        miss_v=int((content & ~raw['obs_vision'][0].bool()).sum())
        b=move_to_device(raw,device); o=model(b); prob=o['probs'][0].cpu().numpy(); r=float(o['regression'][0])
        rows.append({'id':b['id'][0],'pred_class':int(prob.argmax()),'pred_regression':r,'p_negative':prob[0],'p_neutral':prob[1],'p_positive':prob[2],
                     'missing_text_count':miss_t,'missing_audio_count':miss_a,'missing_vision_count':miss_v,
                     'missing_text_rate':miss_t/denom,'missing_audio_rate':miss_a/denom,'missing_vision_rate':miss_v/denom})
    del model; gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--folder',required=True); ap.add_argument('--ensemble',default=str(ROOT/'ensemble.json')); ap.add_argument('--result-dir',default=str(ROOT/'output'/'q2')); ap.add_argument('--device',default=None); args=ap.parse_args()
    ens=json.load(open(args.ensemble,encoding='utf-8'))
    def _ckpt(p):
        q=Path(p)
        return str(q if q.is_absolute() else (ROOT/q))
    ens['classification_checkpoints']=[_ckpt(x) for x in ens['classification_checkpoints']]
    ens['regression_checkpoints']=[_ckpt(x) for x in ens['regression_checkpoints']]
    device=get_device(args.device); out=Path(args.result_dir); tmp=out/'per_model_predictions'; tmp.mkdir(parents=True,exist_ok=True)
    cf=[]; rf=[]
    for i,c in enumerate(ens['classification_checkpoints']):
        d=predict_folder(c,args.folder,device); d.to_csv(tmp/f'attachment3_cls_model_{i}.csv',index=False); cf.append(d)
    for i,c in enumerate(ens['regression_checkpoints']):
        d=predict_folder(c,args.folder,device); d.to_csv(tmp/f'attachment3_reg_model_{i}.csv',index=False); rf.append(d)
    cls=combine_prediction_frames(cf,ens['classification']['weights'],[1/len(cf)]*len(cf)); reg=combine_prediction_frames(rf,[1/len(rf)]*len(rf),ens['regression']['weights']); cls=apply_class_calibration(cls,ens['classification'].get('calibration',{})); reg=apply_reg_calibration(reg,ens['regression'].get('calibration',{}))
    final=cls.copy(); final['pred_regression']=reg.pred_regression
    # Missingness diagnostics are input-only metadata, never pseudo-labels and never used to fit the model.
    meta=cf[0][['id','missing_text_count','missing_audio_count','missing_vision_count','missing_text_rate','missing_audio_rate','missing_vision_rate']].copy()
    final=final.merge(meta,on='id',how='left').sort_values('id')
    final.to_csv(out/'attachment3_predictions.csv',index=False); print(final)
if __name__=='__main__': main()
