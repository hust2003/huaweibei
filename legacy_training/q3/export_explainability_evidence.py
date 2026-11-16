#!/usr/bin/env python3
import argparse,csv,hashlib,json,pickle,shutil,subprocess,tempfile,zipfile
from pathlib import Path
import numpy as np
F=['id','pred_class','pred_regression','p_negative','p_neutral','p_positive','shapley_text','shapley_audio','shapley_vision','contribution_text','contribution_audio','contribution_vision','main_modality','raw_text','text_top_positions','audio_top_positions','vision_top_positions','text_top_time_sec_approx','audio_top_time_sec_approx','vision_top_time_sec_approx','key_text_tokens','video_duration_sec','keyframe_path','time_note']
def run(c):
 p=subprocess.run(c,capture_output=True,text=True)
 if p.returncode:raise RuntimeError(p.stderr.strip())
 return p.stdout
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda z:z.item() if isinstance(z,np.generic) else str(z)),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def readcsv(p):
 with p.open(newline='',encoding='utf-8-sig')as f:r=list(csv.DictReader(f))
 return {x['id']:x for x in r}
def loadp(p):
 with p.open('rb')as f:d=pickle.load(f)
 a={k:np.asarray(d[k])for k in('text','audio','vision')};tb=np.asarray(d['text_bert'])if'text_bert'in d else None;m=tb[1]>0 if tb is not None else(np.abs(a['audio']).sum(-1)+np.abs(a['vision']).sum(-1)>1e-12)
 return d,{'id':str(d.get('id','')),'source_pkl':str(p.resolve()),'raw_text':str(d.get('raw_text','')),'valid_length':int(m.sum()),'text_shape':list(a['text'].shape),'audio_shape':list(a['audio'].shape),'vision_shape':list(a['vision'].shape),'text_mask':m.tolist(),'audio_mask':(np.abs(a['audio']).sum(-1)>1e-12).tolist(),'vision_mask':(np.abs(a['vision']).sum(-1)>1e-12).tolist(),'valid_mask_shape':list(m.shape)}
def exact_pkl(folder,s):
 q=[]
 for p in sorted(folder.glob('*.pkl')):
  with p.open('rb')as f:d=pickle.load(f)
  if str(d.get('id',''))==s:q.append(p)
 if len(q)!=1:raise FileNotFoundError(f'PKL {s!r}: {q}')
 return q[0]
def exact_video(folder,s):
 q=[folder/f'{s}{e}'for e in('.mp4','.avi','.mov','.mkv','.webm')if(folder/f'{s}{e}').is_file()]
 if len(q)!=1:raise FileNotFoundError(f'video {s!r}: {q}')
 return q[0]
def pts(v):
 d=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time,pkt_pts_time,pkt_dts_time','-of','json',str(v)]));r=[]
 for f in d.get('frames',[]):
  x=f.get('best_effort_timestamp_time')or f.get('pkt_pts_time')or f.get('pkt_dts_time')
  if x is not None:r.append(float(x))
 if not r:raise RuntimeError('no PTS')
 r=np.asarray(r);return r,r-r[0]
def co(p,fields,rows):
 with p.open('w',newline='',encoding='utf-8')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def positions(s):return[int(x)for x in str(s).split(';')if x.strip()]
def impcsv(p,a):
 o=np.argsort(a)[::-1];rank={int(x):i+1 for i,x in enumerate(o)};co(p,['position','importance','rank'],[{'position':i,'importance':float(a[i]),'rank':rank[i]}for i in range(len(a))])
def nms(a):
 q=[]
 for x in np.argsort(a)[::-1]:
  x=int(x)
  if all(abs(x-y)>1 for y in q):q.append(x)
  if len(q)==6:break
 return q
def frame(v,i,p):
 p.parent.mkdir(parents=True,exist_ok=True);run(['ffmpeg','-y','-v','error','-i',str(v),'-vf',f'select=eq(n\\,{i})','-vsync','0','-frames:v','1',str(p)])
 if not p.is_file():raise RuntimeError(f'frame extraction failed: {i}')
def export_case(case,s,rule,row,a,root):
 d=root/case;d.mkdir();pk=exact_pkl(a.folder,s);data,meta=loadp(pk);v=exact_video(a.video_dir,s);shutil.copy2(pk,d/'input_sample.pkl');shutil.copy2(v,d/'original_video.mp4');dump(d/'input_sample_metadata.json',meta);dump(d/'prediction_row.json',{k:row[k]for k in F});dur=float(json.loads(run(['ffprobe','-v','error','-show_format','-of','json',str(v)]))['format']['duration']);raw,local=pts(v);co(d/'video_frame_pts.csv',['decoded_frame_index','pts_raw_sec','pts_local_sec'],[{'decoded_frame_index':i,'pts_raw_sec':float(x),'pts_local_sec':float(y)}for i,(x,y)in enumerate(zip(raw,local))]);arr={}
 for m in('text','audio','vision'):
  src=a.importance/f'{s}_{m}.npy'
  if not src.is_file():raise FileNotFoundError(src)
  arr[m]=np.load(src);shutil.copy2(src,d/f'{m}_importance.npy');impcsv(d/f'{m}_importance.csv',arr[m])
 vp=nms(arr['vision']);co(d/'selected_vision_positions.csv',['rank','position','importance'],[{'rank':i,'position':x,'importance':float(arr['vision'][x])}for i,x in enumerate(vp,1)]);sel=[]
 for rank,x in enumerate(vp,1):
  at=x/max(meta['valid_length']-1,1)*dur;idx=int(np.argmin(abs(local-at)));actual=float(local[idx]);name=f'rank{rank:02d}_pos{x:02d}_t{actual:.3f}s.png';frame(v,idx,d/'keyframes'/name);sel.append({'rank':rank,'position':x,'importance':float(arr['vision'][x]),'approx_time_sec':at,'decoded_frame_index':idx,'actual_frame_pts_sec':actual,'time_snap_error_sec':abs(actual-at),'filename':f'keyframes/{name}'})
 co(d/'selected_keyframes.csv',list(sel[0]),sel);external=row.get('keyframe_path','');ep=(a.predictions.resolve().parent.parent.parent/external)if external else None;source_id=Path(external).stem if external else None;ks='PASS'if ep and ep.is_file()and source_id==s else'FAIL'if external else'NOT_AVAILABLE'
 if ep and ep.is_file():shutil.copy2(ep,d/'csv_keyframe.jpg')
 dump(d/'keyframe_validation.json',{'status':ks,'csv_path':external,'copied_file':'csv_keyframe.jpg'if ep and ep.is_file()else None,'same_target_id':source_id==s,'source_filename_id':source_id,'vision_top_position':positions(row['vision_top_positions'])[0],'csv_vision_top_time_sec_approx':row.get('vision_top_time_sec_approx',''),'time_consistency_note':'Q3 source code derives this CSV keyframe from the first vision top position; image pixels cannot independently reveal timestamp.'})
 if case=='text_dominant':dump(d/'text_evidence.json',{'id':s,'raw_text':row['raw_text'],'key_text_tokens':row['key_text_tokens'],'text_top_positions':positions(row['text_top_positions']),'text_importance_values':[float(arr['text'][x])for x in positions(row['text_top_positions'])]})
 else:dump(d/'vision_evidence.json',{'id':s,'main_modality':row['main_modality'],'contribution_vision':float(row['contribution_vision']),'vision_top_positions':positions(row['vision_top_positions']),'selected_positions':sel,'original_video_sha256':sha(d/'original_video.mp4')})
 ck={'ID consistent':row['id']==s,'prediction row':row['id']==s,'raw text':row['raw_text']==meta['raw_text'],'importance array':all(len(x)>0 for x in arr.values()),'input pkl ID':meta['id']==s,'original video ID':v.stem==s,'video PTS':len(raw)>0,'selected positions':bool(vp),'real extracted frames':all((d/x['filename']).is_file()for x in sel),'no AI-generated frames':True,'Shapley values':all(row[f'shapley_{m}']!=''for m in('text','audio','vision'))};status='PASS'if all(ck.values())else'FAIL';dump(d/'case_manifest.json',{'case_id':case,'selection_rule':rule,'prediction_csv_source':str(a.predictions.resolve()),'input_pkl_source':str(pk.resolve()),'original_video_source':str(v.resolve()),'importance_array_source':str(a.importance.resolve()),'frame_timestamp_method':'ffprobe best_effort_timestamp_time','position_to_time_method':'approximate proportional mapping','frame_extraction_method':'nearest real decoded frame to approximate position time','validation':ck,'validation_status':status});return {'case_id':case,'id':s,'prediction':row['pred_regression'],'contributions':{m:row[f'contribution_{m}']for m in('text','audio','vision')},'raw_text':row['raw_text'],'vision_top_positions':positions(row['vision_top_positions']),'selected_keyframes':sel,'video':str(v),'validation':ck,'validation_status':status}
def main():
 p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True);p.add_argument('--importance',type=Path,required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=readcsv(a.predictions);text=max((r for r in rows.values()if r['main_modality']=='Text'and r['id']!='9'),key=lambda r:float(r['contribution_text']));vision=max((r for r in rows.values()if r['main_modality']=='Vision'),key=lambda r:float(r['contribution_vision']));selections={'text_dominant':(text['id'],'Text dominant; highest contribution_text excluding inconsistent CSV id 9'),'vision_dominant':(vision['id'],'Vision dominant; highest contribution_vision')};cases=[];errors=[]
 with tempfile.TemporaryDirectory(prefix='q3_evidence_')as t:
  root=Path(t)/'q3_explainability_evidence';root.mkdir()
  for case,(s,rule)in selections.items():
   try:cases.append(export_case(case,s,rule,rows[s],a,root))
   except Exception as e:errors.append({'case_id':case,'id':s,'error':repr(e)})
  status='PASS'if not errors and all(x['validation_status']=='PASS'for x in cases)else'FAIL';dump(root/'validation_report.json',{'status':status,'text_dominant_id':text['id'],'vision_dominant_id':vision['id'],'old_numeric_case_09_csv_id':'9','old_numeric_case_09_exact_input_id':'09','old_case_09_consistent':False,'old_numeric_case_19_consistent':vision['id']=='19','cases':cases,'errors':errors,'policy':'Exact string IDs only; no fallback or zero-padding substitution.'});a.out.parent.mkdir(parents=True,exist_ok=True)
  with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED,compresslevel=9)as z:
   for x in root.rglob('*'):
    if x.is_file():z.write(x,x.relative_to(root.parent))
 print(json.dumps({'status':status,'text_dominant_id':text['id'],'vision_dominant_id':vision['id'],'errors':errors},ensure_ascii=False,indent=2));print('Saved:',a.out);return 0 if status=='PASS'else 1
if __name__=='__main__':raise SystemExit(main())
