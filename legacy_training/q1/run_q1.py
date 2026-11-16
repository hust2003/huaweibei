from __future__ import annotations
import argparse,subprocess,sys,pickle
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.video_utils import video_duration
from src.visualization import plot_q1_summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--video-root',required=True); ap.add_argument('--label-xlsx',required=True); ap.add_argument('--result-dir',default=str(ROOT/'result/result1')); ap.add_argument('--extract',action='store_true'); ap.add_argument('--workers',type=int,default=4); args=ap.parse_args()
    out=Path(args.result_dir); out.mkdir(parents=True,exist_ok=True); work=out/'mmsa_fet_dataset'
    df=pd.read_excel(args.label_xlsx,dtype={'video_id':str,'clip_id':str}); records=[]
    for _,r in df.iterrows():
        vp=Path(args.video_root)/str(r.video_id)/f'{r.clip_id}.mp4'; records.append({'sample_id':f'{r.video_id}$_${r.clip_id}','video_id':str(r.video_id),'clip_id':str(r.clip_id),'text':str(r.text),'label':float(r.label),'annotation':str(r.annotation),'video_path':str(vp),'duration_sec':video_duration(vp),'exists':vp.exists()})
    m=pd.DataFrame(records); m.to_csv(out/'attachment1_manifest.csv',index=False); plot_q1_summary(m,out/'figures')
    subprocess.check_call([sys.executable,str(ROOT/'q1/prepare_mmsa_fet_dataset.py'),'--video-root',args.video_root,'--label-xlsx',args.label_xlsx,'--out',str(work)])
    if args.extract:
        raw=out/'features_raw.pkl'; norm=out/'features_aligned_50.pkl'
        subprocess.check_call([sys.executable,str(ROOT/'q1/extract_mmsa_fet.py'),'--dataset-dir',str(work),'--out',str(raw),'--workers',str(args.workers),'--config',str(ROOT/'configs/mmsa_fet_aligned_reference.json')])
        subprocess.check_call([sys.executable,str(ROOT/'q1/normalize_to_50.py'),'--input',str(raw),'--output',str(norm)])
        with open(norm,'rb') as f:d=pickle.load(f)
        # all Attachment-1 samples use test mode. Save both a 100-row wide audit and
        # a 300-row long table matching the report request (sample x modality).
        s=d.get('test',next(iter(d.values()))); wide=[]; long=[]
        manifest_by_id={str(r.sample_id):r for _,r in m.iterrows()}
        for i,sid0 in enumerate(s.get('id',[])):
            sid=str(sid0); meta=manifest_by_id.get(sid)
            duration=float(meta.duration_sec) if meta is not None and pd.notna(meta.duration_sec) else np.nan
            rec={'sample_id':sid,'duration_sec':duration}
            for mod,key,lenkey in [('Text','text','text_lengths'),('Audio','audio','audio_lengths'),('Vision','vision','vision_lengths')]:
                if key not in s: continue
                arr=np.asarray(s[key][i]); valid=int(np.asarray(s.get(lenkey,[min(50,arr.shape[0])]*len(s.get('id',[])))).reshape(-1)[i])
                dim=int(arr.shape[-1]) if arr.ndim>=2 else 1
                rec[f'{key}_shape']=str(arr.shape); rec[f'{key}_valid_length']=valid; rec[f'{key}_dim']=dim
                long.append({'sample_id':sid,'modality':mod,'original_valid_duration_sec':duration,
                             'standardized_sequence_length':50,'effective_length':valid,'feature_dimension':dim,
                             'alignment_granularity':'truncate-and-right-zero-pad','padding_rule':'right zero padding to 50; truncate after 50',
                             'feature_shape':str(arr.shape)})
            wide.append(rec)
        pd.DataFrame(wide).to_csv(out/'feature_summary_wide_100.csv',index=False)
        pd.DataFrame(long).to_csv(out/'feature_summary_100.csv',index=False)
        subprocess.check_call([sys.executable,str(ROOT/'q1/visualize_alignment.py'),'--normalized',str(norm),'--raw',str(raw),'--out',str(out/'paper_figures')])
    print('Q1 outputs:',out)
if __name__=='__main__': main()
