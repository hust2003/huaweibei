"""Pin and inspect official baseline sources on the data disk; never execute them."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import time

import requests

ROOT=Path(__file__).resolve().parents[1]
REPOS=[('MMIN','AIM3-RUC/MMIN','master'),('SMIL','deep-real/SMIL',None),('EMOE','fuyyyyy/EMOE',None)]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    records=[]; session=requests.Session()
    for name,repo,preferred in REPOS:
        record={'name':name,'repo':repo,'official_url':f'https://github.com/{repo}','executed':False}
        try:
            response=session.get(f'https://api.github.com/repos/{repo}',timeout=(10,30)); response.raise_for_status(); info=response.json()
            branch=preferred or info['default_branch']
            response=session.get(f'https://api.github.com/repos/{repo}/commits/{branch}',timeout=(10,30)); response.raise_for_status()
            commit=response.json()['sha']; license_info=info.get('license') or {}
            record.update(branch=branch,commit=commit,license=license_info.get('spdx_id','not_provided'),
                          repository_size_KiB=info.get('size'))
            if info.get('size',0)>100000: raise RuntimeError('Repository exceeds 100MB metadata size; requires selective retrieval')
            destination=ROOT/'data/external/baselines'/name
            if not destination.resolve().is_relative_to(Path('/root/autodl-tmp')): raise RuntimeError('Source downloads must be on data disk')
            if destination.exists(): raise FileExistsError(destination)
            destination.mkdir(parents=True); archive=destination/'source.tar.gz'
            print(f'Downloading official {name}, commit={commit}, license={record["license"]}',flush=True)
            digest=hashlib.sha256(); count=0; started=time.monotonic(); last=started; last_count=0
            with session.get(f'https://api.github.com/repos/{repo}/tarball/{commit}',stream=True,timeout=(10,45)) as response:
                response.raise_for_status()
                with archive.open('xb') as handle:
                    for chunk in response.iter_content(256*1024):
                        if not chunk: continue
                        handle.write(chunk); digest.update(chunk); count+=len(chunk); current=time.monotonic()
                        if count>100*1024*1024: raise RuntimeError('Source archive exceeds 100MB limit')
                        if current-last>=5:
                            print(f'[{name}] {count/1e6:.2f} MB | {(count-last_count)/(current-last)/1e6:.2f} MB/s',flush=True)
                            last=current; last_count=count
            extracted=[]
            with tarfile.open(archive,'r:gz') as tar:
                for member in tar:
                    if not member.isfile(): continue
                    relative=PurePosixPath(member.name)
                    if relative.is_absolute() or '..' in relative.parts: raise RuntimeError('Unsafe source archive path')
                    relative=Path(*relative.parts[1:])
                    if relative.suffix.lower() not in ('.py','.json','.md','.txt','.sh','.yaml','.yml','.toml','.cfg') and not relative.name.lower().startswith('license'):
                        continue
                    if member.size>5*1024*1024: continue
                    target=destination/'source'/relative; target.parent.mkdir(parents=True,exist_ok=True)
                    payload=tar.extractfile(member).read(); target.write_bytes(payload)
                    extracted.append({'path':relative.as_posix(),'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
            record.update(status='official_source_staged_not_executed',archive_sha256=digest.hexdigest(),archive_bytes=count,
                          archive_average_MB_per_second=count/max(time.monotonic()-started,1e-6)/1e6,
                          path=str(destination.resolve()),source_files=extracted)
            (destination/'provenance.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
            print(f'[{name}] source ready: {len(extracted)} files, {count/1e6:.2f} MB; no training executed',flush=True)
        except Exception as error:
            record.update(status='source_retrieval_requires_review',error=str(error))
            print(f'{name}: {error}',flush=True)
        records.append(record)
        (args.output/'baseline_sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Official baseline source staging completed; see baseline_sources.json',flush=True)


if __name__=='__main__': main()
