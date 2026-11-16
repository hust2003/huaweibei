from __future__ import annotations
import argparse,sys,json,gc
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import list_pkls,load_single_sample
from src.checkpoint import load_model
from src.utils import get_device,move_to_device
from src.ensemble import combine_prediction_frames,apply_class_calibration,apply_reg_calibration
from src.explain import exact_modality_shapley,temporal_occlusion
from src.video_utils import find_video_for_id,video_duration,position_to_approx_time,extract_frame
from src.visualization import plot_global_shapley,plot_q3_summary

@torch.no_grad()
def predict_folder(ckpt,folder,device):
    model,_=load_model(ckpt,device); rows=[]
    for p in list_pkls(folder):
        b=move_to_device(load_single_sample(p),device); o=model(b); prob=o['probs'][0].cpu().numpy(); r=float(o['regression'][0])
        rows.append({'id':b['id'][0],'pred_class':int(prob.argmax()),'pred_regression':r,'p_negative':prob[0],'p_neutral':prob[1],'p_positive':prob[2]})
    del model; gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--folder',required=True); ap.add_argument('--video-dir',default=None); ap.add_argument('--ensemble',required=True); ap.add_argument('--result-dir',default=str(ROOT/'result/result3')); ap.add_argument('--device',default=None); ap.add_argument('--skip-temporal',action='store_true'); args=ap.parse_args()
    ens=json.load(open(args.ensemble,encoding='utf-8')); device=get_device(args.device); out=Path(args.result_dir); out.mkdir(parents=True,exist_ok=True); tmp=out/'per_model_predictions'; tmp.mkdir(exist_ok=True)
    tokenizer=None
    try:
        ck0=torch.load(ens['classification_checkpoints'][0],map_location='cpu'); cfg0=ck0['config']
        if cfg0.get('text_backend','bert')=='bert':
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(cfg0.get('text_model','google-bert/bert-large-uncased'),cache_dir=cfg0.get('hf_cache_dir'))
    except Exception as e:
        print('Tokenizer unavailable for key-text decoding:',e)
    cf=[]; rf=[]
    for i,c in enumerate(ens['classification_checkpoints']):
        d=predict_folder(c,args.folder,device); d.to_csv(tmp/f'q3_cls_model_{i}.csv',index=False); cf.append(d)
    for i,c in enumerate(ens['regression_checkpoints']):
        d=predict_folder(c,args.folder,device); d.to_csv(tmp/f'q3_reg_model_{i}.csv',index=False); rf.append(d)
    cls=combine_prediction_frames(cf,ens['classification']['weights'],[1/len(cf)]*len(cf)); reg=combine_prediction_frames(rf,[1/len(rf)]*len(rf),ens['regression']['weights']); cls=apply_class_calibration(cls,ens['classification'].get('calibration',{})); reg=apply_reg_calibration(reg,ens['regression'].get('calibration',{}))
    final=cls.copy(); final['pred_regression']=reg.pred_regression; final=final.sort_values('id').reset_index(drop=True)
    final.to_csv(out/'attachment4_predictions.csv',index=False)

    # explanations for final classification ensemble; accumulate model-level Shapley/occlusion using learned ensemble weights
    pkls={load_single_sample(p)['id'][0]:p for p in list_pkls(args.folder)}
    shap_acc={sid:np.zeros(3,float) for sid in final.id}; temp_acc={sid:{m:None for m in ['text','audio','vision']} for sid in final.id}
    cls_weights=np.asarray(ens['classification']['weights'],float)
    for mi,c in enumerate(ens['classification_checkpoints']):
        model,_=load_model(c,device)
        for _,row in final.iterrows():
            sid=str(row.id); b=load_single_sample(pkls[sid]); target=int(row.pred_class)
            phi,_=exact_modality_shapley(model,b,device,target); shap_acc[sid]+=cls_weights[mi]*np.array([phi['text'],phi['audio'],phi['vision']])
            if not args.skip_temporal:
                imp,_=temporal_occlusion(model,b,device,target,window=1)
                for m in imp:
                    if temp_acc[sid][m] is None: temp_acc[sid][m]=cls_weights[mi]*imp[m]
                    else: temp_acc[sid][m]+=cls_weights[mi]*imp[m]
        del model; gc.collect();
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    rows=[]; imp_dir=out/'importance_arrays'; imp_dir.mkdir(exist_ok=True)
    for _,pred in final.iterrows():
        sid=str(pred.id); b=load_single_sample(pkls[sid]); valid=b['valid_mask'][0].numpy().astype(bool); valid_len=int(valid.sum()); s=shap_acc[sid]
        denom=np.abs(s).sum()+1e-12; contrib=np.abs(s)/denom; main=['Text','Audio','Vision'][int(np.argmax(contrib))]
        rec={**pred.to_dict(),'shapley_text':s[0],'shapley_audio':s[1],'shapley_vision':s[2],
             'contribution_text':contrib[0],'contribution_audio':contrib[1],'contribution_vision':contrib[2],'main_modality':main,
             'raw_text':b['raw_text'][0]}
        vpath=find_video_for_id(args.video_dir,sid); dur=video_duration(vpath) if vpath else None; rec['video_duration_sec']=dur
        if not args.skip_temporal:
            tops={}
            for m in ['text','audio','vision']:
                a=temp_acc[sid][m]; np.save(imp_dir/f'{sid}_{m}.npy',a); inds=np.argsort(a)[::-1][:5]; tops[m]=inds.tolist(); rec[f'{m}_top_positions']=';'.join(map(str,inds))
                if len(inds):
                    tsec=position_to_approx_time(int(inds[0]),valid_len,dur); rec[f'{m}_top_time_sec_approx']=tsec
                    if dur is not None:
                        half=dur/max(valid_len,1)/2; rec[f'{m}_top_time_start_sec_approx']=max(0,tsec-half); rec[f'{m}_top_time_end_sec_approx']=min(dur,tsec+half)
            if tokenizer is not None and b.get('text_bert') is not None:
                ids=b['text_bert'][0,0].numpy(); tinds=np.argsort(temp_acc[sid]['text'])[::-1][:5]; rec['key_text_tokens']=' '.join(tokenizer.convert_ids_to_tokens([int(ids[j]) for j in tinds if int(ids[j]) not in (0,101,102)]))
            if vpath and dur is not None and temp_acc[sid]['vision'] is not None:
                vind=int(np.argmax(temp_acc[sid]['vision'])); vt=position_to_approx_time(vind,valid_len,dur); kf=extract_frame(vpath,vt,out/'keyframes'/f'{sid}.jpg'); rec['keyframe_path']=str(kf) if kf else ''
            rec['time_note']='Approximate proportional mapping only.'
        rows.append(rec)
    edf=pd.DataFrame(rows); edf.to_csv(out/'attachment4_predictions_and_explanations.csv',index=False); plot_global_shapley(out/'attachment4_predictions_and_explanations.csv',out/'figures'); plot_q3_summary(out/'attachment4_predictions_and_explanations.csv',out/'figures',None if args.skip_temporal else imp_dir)
    print('Saved Q3 outputs to',out)
if __name__=='__main__': main()
