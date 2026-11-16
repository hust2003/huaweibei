"""Selectively pin baseline text sources; skip model weights, datasets and binaries."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path,PurePosixPath
import time
import requests

ROOT=Path(__file__).resolve().parents[1]
REPOS=[('TFRNet','thuiar/TFR-Net',True),('EMT_DLFR','sunlicai/EMT-DLFR',True),
       ('HME','YetZzzzzz/HME',True),('QA_MoE_candidate','U235-Aurora/QA-MoE',False),
       ('MulT','yaohungt/Multimodal-Transformer',True)]
EXTENSIONS={'.py','.json','.yaml','.yml','.md','.toml','.cfg','.txt','.sh'}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true',help='Reuse only existing source files whose Git blob hash matches the pinned tree')
    parser.add_argument('--only',nargs='+',choices=[r[0] for r in REPOS],help='Retrieve only the selected independently audited repositories')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); records=[]
    for name,repo,confirmed in REPOS:
        if args.only and name not in args.only: continue
        record={'name':name,'repo':repo,'url':f'https://github.com/{repo}',
                'author_source_confirmed':confirmed,'executed':False}
        try:
            def api(suffix):
                r=requests.get(f'https://api.github.com/repos/{repo}{suffix}',timeout=(10,40)); r.raise_for_status(); return r.json()
            info=api(''); branch=info['default_branch']; commit=api('/commits/'+branch)['sha']
            tree=api('/git/trees/'+commit+'?recursive=1')
            if tree.get('truncated'): raise RuntimeError('Truncated source tree; explicit review required')
            destination=(ROOT/'data/external/baselines'/name).resolve()
            if not destination.is_relative_to('/root/autodl-tmp'): raise RuntimeError('Data disk required')
            if destination.exists() and not args.resume: raise FileExistsError('Destination exists; use --resume for hash-checked reuse')
            destination.mkdir(parents=True,exist_ok=args.resume)
            previous=destination/'provenance.json'
            if previous.exists() and json.loads(previous.read_text())['commit']!=commit:
                raise RuntimeError('Pinned source commit changed; do not overwrite')
            record.update(commit=commit,branch=branch,license=(info.get('license') or {}).get('spdx_id','not_provided'),
                          status='retrieving_text_sources',path=str(destination))
            choices=[]
            for item in tree['tree']:
                p=PurePosixPath(item['path']); low=[s.lower() for s in p.parts]
                if item['type']!='blob' or p.is_absolute() or '..' in p.parts: continue
                if any(s in {'bert_en','pretrained_model','pretrained','datasets','__pycache__','.vscode'} for s in low): continue
                if p.suffix.lower() not in EXTENSIONS and not p.name.lower().startswith('license'): continue
                if item.get('size',0)>512*1024: continue
                choices.append(item)
            if len(choices)>250: raise RuntimeError('Unexpected text source count')
            started=time.monotonic(); last=started; total=0; files=[]
            print(f'Pinned {name} commit={commit}; fetching {len(choices)} text files only; weights/data excluded',flush=True)
            def fetch(item):
                cached=destination/'source'/item['path']
                if cached.exists(): payload=cached.read_bytes()
                elif item.get('size')==0: payload=b''
                else:
                    response=requests.get(f'https://raw.githubusercontent.com/{repo}/{commit}/{item["path"]}',timeout=(10,45))
                    if response.ok: payload=response.content
                    else:
                        blob=api('/git/blobs/'+item['sha'])
                        if blob.get('encoding')!='base64': raise RuntimeError('Unsupported Git blob encoding')
                        payload=base64.b64decode(blob['content'])
                if len(payload)!=item.get('size',len(payload)): raise RuntimeError('Source size mismatch')
                git_sha=hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()
                if git_sha!=item['sha']: raise RuntimeError('Git blob hash mismatch')
                return item['path'],payload,item['sha']
            with ThreadPoolExecutor(max_workers=5) as pool:
                for future in as_completed([pool.submit(fetch,item) for item in choices]):
                    relative,payload,blob=future.result(); target=destination/'source'/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists(): target.write_bytes(payload)
                    total+=len(payload)
                    files.append({'path':relative,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest(),'git_blob_sha1':blob})
                    current=time.monotonic()
                    if current-last>=5:
                        print(f'[{name}] {len(files)}/{len(choices)} files, {total/1e6:.3f} MB, mean {total/(current-started)/1e6:.3f} MB/s',flush=True)
                        last=current
            record.update(status='source_staged_not_executed' if confirmed else 'candidate_source_staged_identity_and_paper_fidelity_unverified',
                          files=sorted(files,key=lambda x:x['path']),bytes=total,elapsed_seconds=time.monotonic()-started)
            (destination/'provenance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
            print(f'{name}: verified {len(files)} source blobs, {total/1e6:.3f} MB; no training/install scripts executed',flush=True)
        except Exception as error:
            record.update(status='source_staging_requires_review',error=str(error)); print(f'{name}: {error}',flush=True)
        records.append(record)
        (args.output/'baseline_sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    print('Additional source staging complete; all training remains independently controlled.',flush=True)
    if any(record['status']=='source_staging_requires_review' for record in records):
        raise RuntimeError('Some source retrievals require review; see preserved per-repository status')


if __name__=='__main__': main()
