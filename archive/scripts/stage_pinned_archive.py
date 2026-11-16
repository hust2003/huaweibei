"""Bounded fallback for an already identified author commit when API is limited."""
import argparse
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import time
import zipfile
import requests

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--repo',required=True)
    parser.add_argument('--commit',required=True); parser.add_argument('--name',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',args.repo): raise ValueError('Invalid repository')
    if not re.fullmatch(r'[0-9a-f]{40}',args.commit): raise ValueError('An immutable full commit is required')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.name): raise ValueError('Invalid local label')
    destination=(ROOT/'data/external/baselines'/args.name).resolve()
    if not destination.is_relative_to('/root/autodl-tmp'): raise RuntimeError('Data disk required')
    if destination.exists(): raise FileExistsError('Do not overwrite staged sources')
    url=f'https://codeload.github.com/{args.repo}/zip/{args.commit}'
    started=time.monotonic(); payload=bytearray(); last=started
    print('Fetching bounded pinned source archive:',url,flush=True)
    with requests.get(url,stream=True,timeout=(10,60)) as response:
        response.raise_for_status()
        for chunk in response.iter_content(128*1024):
            payload.extend(chunk)
            if len(payload)>8*1024*1024: raise RuntimeError('Source archive exceeds 8 MiB cap; stop before writing')
            current=time.monotonic()
            if current-last>=2:
                print(f'{len(payload)/1e6:.3f} MB, average {len(payload)/(current-started)/1e6:.3f} MB/s',flush=True); last=current
    archive_hash=hashlib.sha256(payload).hexdigest(); choices=[]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        total=0
        for item in archive.infolist():
            path=PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts: raise RuntimeError('Unsafe archive path')
            if item.is_dir(): continue
            if not path.parts[0].endswith('-'+args.commit): raise RuntimeError('Archive root differs from pinned commit')
            relative=PurePosixPath(*path.parts[1:])
            if relative.suffix.lower() not in {'.py','.md','.txt','.json','.yaml','.yml','.sh'} and not relative.name.lower().startswith('license'): continue
            if any(p.lower() in {'data','datasets','pretrained','pre_trained_models','weights','__pycache__'} for p in relative.parts): continue
            if item.file_size>512*1024: continue
            total+=item.file_size
            if total>4*1024*1024: raise RuntimeError('Selected text source size exceeds limit')
            choices.append((str(relative),archive.read(item)))
    if not choices: raise RuntimeError('No selected text sources')
    destination.mkdir(parents=True); files=[]
    for relative,content in choices:
        target=destination/'source'/relative; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(content)
        files.append({'path':relative,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
    elapsed=time.monotonic()-started
    record={'name':args.name,'repo':args.repo,'url':f'https://github.com/{args.repo}',
        'commit':args.commit,'license':'MIT' if args.name=='MulT' else 'see_source',
        'retrieval':'HTTPS codeload at full immutable commit; Git tree API rate-limited; no independent Git-blob comparison',
        'archive_url':url,'archive_sha256':archive_hash,'archive_bytes':len(payload),
        'archive_average_MB_per_second':len(payload)/elapsed/1e6,'selected_text_bytes':total,
        'files':sorted(files,key=lambda x:x['path']),'status':'pinned_text_source_staged_not_executed',
        'executed':False,'path':str(destination)}
    (destination/'provenance.json').write_text(json.dumps(record,indent=2))
    (args.output/'source_provenance.json').write_text(json.dumps(record,indent=2))
    print(f'Staged {len(files)} text files ({total/1e6:.3f} MB); archive {len(payload)/1e6:.3f} MB at {len(payload)/elapsed/1e6:.3f} MB/s. No vendor scripts executed.',flush=True)


if __name__=='__main__': main()
