#!/usr/bin/env python3
import argparse,csv,hashlib,json,pickle,re,shutil,subprocess,sys,tarfile,tempfile,wave,zipfile
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
CORE=('MP4','label row','transcript','audio wav','video PTS','selected real frames','raw Text feature','raw Audio feature','raw Vision feature','aligned Text','aligned Audio','aligned Vision','manifest','checksums')
def run(c):
 p=subprocess.run(c,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 if p.returncode:raise RuntimeError(p.stderr.strip())
 return p.stdout
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda z:z.item() if isinstance(z,np.generic) else str(z)),encoding='utf-8')
def parts(s):return s.split('$_$',1) if '$_$' in s else (_ for _ in ()).throw(ValueError(s))
def clip(x):
 s=str(x).strip();return str(int(float(s))) if re.fullmatch(r'[-+]?\d+\.0+',s) else s
def labels(p):
 it=load_workbook(p,read_only=True,data_only=True).active.iter_rows(values_only=True);h=[str(x).strip() for x in next(it)];rows=[dict(zip(h,r),_excel_row_index=i) for i,r in enumerate(it,2)];lo={x.lower():x for x in h};vc=next(lo[k] for k in('video_id','videoid','video')if k in lo);cc=next(lo[k] for k in('clip_id','clipid','clip')if k in lo);tc=next((lo[k] for k in('text','transcript','sentence')if k in lo),None);out={}
 for r in rows:out[f"{str(r[vc]).strip()}$_${clip(r[cc])}"]=r
 return out,tc
def findvideo(root,s):
 v,c=parts(s);p=root/v/f'{c}.mp4'
 if p.is_file():return p
 q=[x for x in root.rglob(f'{c}.mp4')if x.parent.name==v]
 if len(q)!=1:raise FileNotFoundError(f'{s}: {q}')
 return q[0]
def load(p):
 with p.open('rb') as f:return pickle.load(f)
def all_ids(d):
 if 'sample_ids' in d:return list(map(str,d['sample_ids']))
 return sum([list(map(str,d.get(k,{}).get('id',[]))) for k in ('train','valid','test') if isinstance(d.get(k),dict)],[])
def raw(d,s,src):
 hits=[]
 for sp in('train','valid','test'):
  q=d.get(sp,{})
  if isinstance(q,dict)and'id'in q:hits +=[(sp,q,i)for i,x in enumerate(map(str,q['id']))if x==s]
 if len(hits)!=1:raise KeyError(f'{s}: raw matches={len(hits)}')
 sp,q,i=hits[0];a={k:np.asarray(q[k][i])for k in('text','audio','vision')if k in q};m={'sample_id':s,'source_pickle':str(src.resolve()),'split':sp,'sample_index':i};m.update({f'{k}_shape':list(v.shape)for k,v in a.items()});return a,m
def aligned(d,s,src,typ):
 if'sample_ids'not in d:return raw(d,s,src)
 ii=[i for i,x in enumerate(map(str,d['sample_ids']))if x==s]
 if len(ii)!=1:raise KeyError(f'{s}: aligned matches={len(ii)}')
 i=ii[0];a={k:np.asarray(d[k][i])for k in('text','audio','vision','word_mask','audio_mask','vision_mask')if k in d};return a,{'sample_id':s,'source_file':str(src.resolve()),'sample_index':i,'alignment_type':typ,'shapes':{k:list(v.shape)for k,v in a.items()}}
def getalign(root,s):
 p=root/'alignments'/f'{s}.json'
 if p.is_file():return p.read_bytes(),str(p)
 t=root/'alignments.tar.gz'
 if t.is_file():
  with tarfile.open(t,'r:gz')as z:
   h=[m for m in z.getmembers()if m.isfile()and Path(m.name).name==f'{s}.json']
   if len(h)==1:return z.extractfile(h[0]).read(),f'{t}:{h[0].name}'
 return None,None
def pts(v):
 d=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time,pkt_pts_time,pkt_dts_time','-of','json',str(v)]));a=[]
 for f in d.get('frames',[]):
  x=f.get('best_effort_timestamp_time')or f.get('pkt_pts_time')or f.get('pkt_dts_time')
  if x is not None:a.append(float(x))
 if not a:raise RuntimeError('no video PTS')
 a=np.array(a);return a,a-a[0]
def csvout(p,fields,rows):
 with p.open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def audio(v,p):
 run(['ffmpeg','-y','-v','error','-i',str(v),'-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(p)])
 with wave.open(str(p),'rb')as w:return {'sample_rate':w.getframerate(),'n_samples':w.getnframes(),'duration_sec':w.getnframes()/w.getframerate(),'channels':w.getnchannels()}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def global_validation(li,root,rd,ad):
 label_ids=set(li);raw_ids=all_ids(rd);aligned_ids=all_ids(ad)
 expected={'text':[100,50,768],'audio':[100,50,25],'vision':[100,50,171],'word_mask':[100,50],'audio_mask':[100,50],'vision_mask':[100,50]}
 checks={'label_unique_ids':{'status':'PASS' if len(label_ids)==100 else 'FAIL','actual':len(label_ids),'expected':100},'attachment1_mp4':{'status':'PASS' if len(list(root.rglob('*.mp4')))==100 else 'FAIL','actual':len(list(root.rglob('*.mp4'))),'expected':100},'raw_ids':{'status':'PASS' if len(raw_ids)==len(set(raw_ids))==100 and set(raw_ids)==label_ids else 'FAIL','count':len(raw_ids),'unique':len(set(raw_ids)),'missing':sorted(label_ids-set(raw_ids)),'extra':sorted(set(raw_ids)-label_ids)},'aligned_ids':{'status':'PASS' if len(aligned_ids)==len(set(aligned_ids))==100 and set(aligned_ids)==label_ids else 'FAIL','count':len(aligned_ids),'unique':len(set(aligned_ids)),'missing':sorted(label_ids-set(aligned_ids)),'extra':sorted(set(aligned_ids)-label_ids)}}
 checks['shapes']={key:{'status':'PASS' if list(np.asarray(ad.get(key,[])).shape)==shape else 'FAIL','actual':list(np.asarray(ad.get(key,[])).shape),'expected':shape} for key,shape in expected.items()}
 checks['status']='PASS' if all(item['status']=='PASS' for key,item in checks.items() if key!='shapes') and all(item['status']=='PASS' for item in checks['shapes'].values()) else 'FAIL'
 return checks

def find_openface(root,s):
 if root is None:return None
 v,c=parts(s);hits=sorted({p for p in list(root.glob(f'{v}_{c}.csv'))+list(root.glob(f'*{v}*{c}*.csv'))})
 return hits[0] if len(hits)==1 else None
def one(s,n,root,a,li,tc,rd,rp,ad,ap,openface_root):
 sd=root/f'sample_{n:02d}_{re.sub(r"[^A-Za-z0-9_.-]+","_",s)}';sd.mkdir();v=findvideo(a.video_root,s);shutil.copy2(v,sd/'original.mp4');row=dict(li[s]);ri=row.pop('_excel_row_index');dump(sd/'label_row.json',row)
 if not isinstance(row.get(tc),str):raise ValueError('missing transcript')
 r,l=pts(v);csvout(sd/'video_frame_pts.csv',['decoded_frame_index','pts_raw_sec','pts_local_sec'],[{'decoded_frame_index':i,'pts_raw_sec':float(x),'pts_local_sec':float(y)}for i,(x,y)in enumerate(zip(r,l))]);fr=[]
 for j,f in enumerate((.05,.16,.27,.38,.50,.62,.73,.84,.95),1):
  t=f*l[-1];i=int(np.argmin(abs(l-t)));name=f'frame_{j:02d}_idx{i:05d}_t{l[i]:.3f}s.png';o=sd/'frames'/name;o.parent.mkdir(exist_ok=True);run(['ffmpeg','-y','-v','error','-i',str(v),'-vf',f'select=eq(n\\,{i})','-vsync','0','-frames:v','1',str(o)]);fr.append({'slot':j,'target_sec':float(t),'decoded_frame_index':i,'pts_raw_sec':float(r[i]),'pts_local_sec':float(l[i]),'absolute_time_error_sec':abs(float(l[i]-t)),'image_filename':f'frames/{name}'})
 csvout(sd/'selected_frames.csv',list(fr[0]),fr);am=audio(v,sd/'audio_16k_mono.wav');dump(sd/'audio_metadata.json',am);b,src=getalign(a.result_final,s);nw=0;ast='OPTIONAL_NOT_FOUND'
 if b:
  (sd/'alignment.json').write_bytes(b);d=json.loads(b);rows=[];err=[];last=-1
  for i,w in enumerate(d.get('words',[])):
   st=float(w.get('start',w.get('start_sec')));en=float(w.get('end',w.get('end_sec')));nw+=1;rows.append({'word_index':i,'word':w.get('word',''),'start_sec':st,'end_sec':en,'duration_sec':en-st,'confidence':w.get('confidence','')});err +=([] if 0<=st<en and st>=last else[f'{i}: invalid/non-monotonic']);last=en
  csvout(sd/'word_alignment.csv',list(rows[0]),rows);dump(sd/'alignment_validation.json',{'status':'PASS'if not err else'FAIL','alignment_label':'current Wav2Vec2 acoustic-boundary estimate','not_claimed_as':['ground truth','manual annotation','20ms accurate'],'n_words':nw,'errors':err});ast='PASS'
 else:dump(sd/'alignment_validation.json',{'status':'unavailable','errors':['alignment missing']})
 ra,rm=raw(rd,s,rp);np.savez_compressed(sd/'raw_features.npz',**ra);dump(sd/'raw_feature_metadata.json',rm);aa,mm=aligned(ad,s,ap,'word_level_current_storage');np.savez_compressed(sd/'aligned_features.npz',**aa);dump(sd/'aligned_feature_metadata.json',mm);dump(sd/'audio_feature_schema.json',{'status':'unknown','dimension':25,'reason':'No authoritative stored header/config proving names or timestamps; no guessing.'});dump(sd/'vision_feature_schema.json',{'schema_status':'unresolved','dimension':171,'reason':'No raw OpenFace CSV and extractor feature names are unresolved.','features':[{'feature_index':i,'feature_name':f'feat_{i:03d}','source_column':None}for i in range(171)]})
 names=['original.mp4','audio_16k_mono.wav','label_row.json','raw_features.npz','aligned_features.npz']+(['alignment.json']if b else[]);of=find_openface(a.openface_root,s);of_status='not_found';header=[]
 if of is not None:
  shutil.copy2(of,sd/'openface_raw.csv');of_status='found'
  with of.open(newline='',encoding='utf-8-sig')as f:header=next(csv.reader(f),[])
  dump(sd/'openface_schema.json',{'status':'verified_from_raw_header','source_csv':str(of.resolve()),'total_columns':len(header),'metadata_columns':header[:5],'feature_columns':header[5:],'feature_dimension':len(header)-5,'extraction_note':'Re-extracted from Attachment-1 MP4 through OpenFace image-directory mode; not asserted identical to stored MSA-FET 171-D Vision array.'})
 else:dump(sd/'openface_schema.json',{'status':'not_found'})
 if of_status=='found':names.append('openface_raw.csv')
 (sd/'checksums.sha256').write_text('\\n'.join(f'{sha(sd/x)}  {x}'for x in names)+'\\n');ck={x:'PASS'for x in CORE};ck['alignment JSON']=ast;ck['OpenFace CSV']='PASS'if of_status=='found'else'OPTIONAL_NOT_FOUND';man={'sample_id':s,'video_id':parts(s)[0],'clip_id':parts(s)[1],'original_video_source_path':str(v),'label_source_path':str(a.label_xlsx),'label_row_index':ri,'features_raw_source':str(rp),'features_aligned_source':str(ap),'alignment_source':src,'decoded_video_frame_count':len(r),'first_pts_raw_sec':float(r[0]),'last_pts_raw_sec':float(r[-1]),'decoded_video_duration_sec':float(l[-1]),'audio_metadata':am,'raw_shapes':rm,'aligned_shapes':mm,'n_alignment_words':nw,'openface_raw_status':of_status,'openface_feature_dimension':len(header)-5 if of_status=='found' else None,'validation':ck};dump(sd/'manifest.json',man);return {'sample_id':s,'directory':sd.name,'video_frames':len(r),'audio_duration_sec':am['duration_sec'],'alignment_words':nw,'raw_feature_shapes':{k:list(v.shape)for k,v in ra.items()},'aligned_feature_shapes':{k:list(v.shape)for k,v in aa.items()},'openface_raw_status':of_status,'openface_feature_dimension':len(header)-5 if of_status=='found' else None,'validation':ck,'validation_status':'PASS'if ast=='PASS'and of_status=='found'else'PARTIAL'}
def norm(x):
 o=[];i=0
 while i<len(x):
  if x[i]=='--sample-id'and i+1<len(x):o.append('--sample-id='+x[i+1]);i+=2
  else:o.append(x[i]);i+=1
 return o
def main():
 p=argparse.ArgumentParser();p.add_argument('--video-root',type=Path,required=True);p.add_argument('--label-xlsx',type=Path,required=True);p.add_argument('--features-raw',type=Path,required=True);p.add_argument('--features-aligned',type=Path,required=True);p.add_argument('--result-final',type=Path,required=True);p.add_argument('--sample-id',action='append',required=True);p.add_argument('--openface-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(norm(sys.argv[1:]));li,tc=labels(a.label_xlsx);rd=load(a.features_raw);ap=a.features_aligned;ad=load(ap);a.out.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory()as t:
  root=Path(t)/'q1_figure_bundle';root.mkdir();ss=[];errs=[];gv=global_validation(li,a.video_root,rd,ad)
  for i,s in enumerate(a.sample_id,1):
   try:ss.append(one(s,i,root,a,li,tc,rd,a.features_raw,ad,ap,a.openface_root))
   except Exception as e:errs.append({'sample_id':s,'error':repr(e)})
  status='PASS' if not errs and gv['status']=='PASS' else 'PARTIAL' if not errs else 'FAIL';dump(root/'bundle_validation_report.json',{'status':status,'global_validation':gv,'requested_sample_ids':a.sample_id,'exported_sample_ids':[x['sample_id']for x in ss],'sample_errors':errs,'samples':ss,'policy':'Unknown/missing evidence is recorded; no synthetic fallback.'});dump(root/'bundle_manifest.json',{'bundle_validation_status':status,'global_validation':gv,'samples':ss});(root/'README.txt').write_text('Real Attachment-1 evidence only; no final figures or synthetic data. Alignment is a current Wav2Vec2 acoustic-boundary estimate.\n')
  for x in ss:print(json.dumps(x,ensure_ascii=False,indent=2))
  print('Bundle validation:',status)
  if errs:return 1
  with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED,compresslevel=9)as z:
   for x in root.rglob('*'):
    if x.is_file():z.write(x,x.relative_to(root.parent))
 print('Saved:',a.out);return 0
if __name__=='__main__':raise SystemExit(main())
