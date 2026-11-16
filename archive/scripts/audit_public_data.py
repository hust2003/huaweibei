"""Audit original public features without changing data or constructing new splits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--dataset',choices=['mosi','mosei','ch_sims'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    with args.data.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''): digest.update(chunk)
    with args.data.open('rb') as handle: dataset=pickle.load(handle)
    rows=[]; splits={}; ids={}; videos={}; issues=[]; protocol_notes=[]
    for split in ('train','valid','test'):
        data=dataset[split]; n=len(data['audio']); split_ids=[str(s) for s in data['id']]
        ids[split]=set(split_ids); videos[split]={s.split('$_$')[0] for s in split_ids}
        reg=np.asarray(data['regression_labels']).reshape(-1)
        sign=np.where(reg<0,0,np.where(reg>0,2,1))
        tb=np.asarray(data['text_bert']); content=(tb[:,1]>0)&~np.isin(tb[:,0],[0,101,102])
        zero_positions={}; zero_scopes={}
        for key in ('audio','vision'):
            feature=np.asarray(data[key]); length=feature.shape[1]
            if args.dataset!='ch_sims' and length==content.shape[1]:
                scope=content; zero_scopes[key]='BERT content positions in provider-aligned input'
            elif key+'_lengths' in data:
                lengths=np.asarray(data[key+'_lengths']).reshape(-1)
                scope=np.arange(length)[None,:]<lengths[:,None]
                zero_scopes[key]='Provider modality lengths; not aligned to text'
            else:
                scope=np.ones(feature.shape[:2],dtype=bool)
                zero_scopes[key]='All stored modality positions, including possible padding; lengths unavailable'
            zero_positions[key]=int(((np.abs(feature).sum(-1)<=1e-12)&scope).sum())
        report={'n':n,'shapes':{key:list(np.shape(data[key])) for key in ('text_bert','text','audio','vision') if key in data},
                'regression_range':[float(reg.min()),float(reg.max())],
                'sign_class_counts':np.bincount(sign,minlength=3).tolist(),'zero_labels':int((reg==0).sum()),
                'mean_content_length':float(content.sum(1).mean()),'duplicate_ids':n-len(ids[split]),
                'nonfinite':{key:int((~np.isfinite(data[key])).sum()) for key in ('text','audio','vision','text_bert') if key in data},
                'zero_positions':zero_positions,'zero_position_scope':zero_scopes,
                'ids_with_source_video_separator':sum('$_$' in sid for sid in split_ids)}
        if 'classification_labels' in data:
            report['provided_classification_sign_mismatches']=int((np.asarray(data['classification_labels']).reshape(-1)!=sign).sum())
        if report['duplicate_ids']: issues.append(f'{split}: duplicate sample IDs')
        if any(report['nonfinite'].values()): issues.append(f'{split}: nonfinite input features require documented preprocessing')
        if report.get('provided_classification_sign_mismatches',0): issues.append(f'{split}: deprecated classification labels differ from sign(regression)')
        splits[split]=report
        rows.extend({'split':split,'id':sid,'regression_label':float(reg[i]),'sign_class':int(sign[i])} for i,sid in enumerate(split_ids))
    overlap={}
    for a,b in (('train','valid'),('train','test'),('valid','test')):
        overlap[f'{a}_{b}']={'sample_ids':len(ids[a]&ids[b]),'source_videos':len(videos[a]&videos[b])}
        if overlap[f'{a}_{b}']['sample_ids']:
            issues.append(f'{a}/{b}: exact sample IDs overlap')
        if overlap[f'{a}_{b}']['source_videos']:
            protocol_notes.append(f'{a}/{b}: {overlap[f"{a}_{b}"]["source_videos"]} shared source-video ID prefixes in the original provider split; do not claim unseen-source-video generalization or change the standard split')
    counts={split:value['n'] for split,value in splits.items()}
    expected={'mosi':{'train':1284,'valid':229,'test':686},
              'mosei':{'train':16326,'valid':1871,'test':4659},
              'ch_sims':{'train':1368,'valid':456,'test':457}}[args.dataset]
    if counts!=expected: issues.append(f'Unexpected {args.dataset} split counts: {counts}; original provider split preserved')
    proposed_metrics={'regression':['MAE','Pearson'],
                      'binary':'MOSI/MOSEI: regression >=0 including zero, >0 after excluding true zero, weighted F1',
                      'fine_grained':'MOSI/MOSEI Acc7: clip to [-3,3], np.rint (nearest integer, ties to even)'}
    if args.dataset=='ch_sims':
        proposed_metrics={'regression':['MAE','Pearson, after documented [-1,1] prediction clipping'],
                          'binary':'MMSA SIMS: non-positive vs positive; true zero retained in non-positive class',
                          'fine_grained':{'Acc3_boundaries':[-.1,.1],'Acc5_boundaries':[-.7,-.1,.1,.7],
                                          'interval_convention':'right-closed; clip to [-1,1]'},
                          'source':'https://github.com/thuiar/MMSA/blob/master/src/MMSA/utils/metricsTop.py'}
    result={'status':('public_data_audit_passed_with_protocol_notes' if protocol_notes else 'public_data_audit_passed') if not issues else 'requires_review',
            'dataset':args.dataset,'path':str(args.data.resolve()),'sha256':digest.hexdigest(),
            'splits':splits,'overlap':overlap,'issues':issues,'protocol_notes':protocol_notes,
            'source_video_parse_rule':'Prefix before $_$; when absent, IDs do not establish original source-video identity',
            'requires_separate_chinese_and_temporal_adapter':args.dataset=='ch_sims',
            'proposed_metrics':proposed_metrics,
            'note':'Original provider split and files preserved. No training, threshold selection or test performance evaluation.'}
    (args.output/'data_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (args.output/'split_ids.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=['split','id','regression_label','sign_class']); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if issues: raise SystemExit('Public data audit requires review before formal training')


if __name__=='__main__': main()
