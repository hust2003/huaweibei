"""Download and hash the original provider's BERT weights, pinned to a commit."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from huggingface_hub import HfApi,snapshot_download

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    repo='google-bert/bert-large-uncased'
    info=HfApi().model_info(repo,files_metadata=True)
    names={s.rfilename:s for s in info.siblings}
    weight='model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin'
    wanted=[n for n in (weight,'config.json','tokenizer.json','tokenizer_config.json','vocab.txt','README.md') if n in names]
    destination=ROOT/'data/pretrained/bert-large-uncased'
    manifest={'repo_id':repo,'revision':info.sha,'purpose':'Original public pretrained weights, independent of competition labels',
              'acquired_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'files':[]}
    (args.output/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Downloading {repo} at {info.sha}: {wanted}',flush=True)
    snapshot_download(repo,revision=info.sha,allow_patterns=wanted,local_dir=destination,max_workers=2)
    for name in wanted:
        path=destination/name; digest=hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(8*1024*1024),b''): digest.update(chunk)
        entry={'name':name,'bytes':path.stat().st_size,'sha256':digest.hexdigest()}
        expected=getattr(names[name].lfs,'sha256',None)
        if expected:
            entry['provider_lfs_sha256']=expected
            if entry['sha256']!=expected: raise RuntimeError(f'Pretrained weight hash mismatch: {name}')
        manifest['files'].append(entry)
    manifest.update(status='original_pretrained_downloaded_verified',path=str(destination))
    for path in (args.output/'provenance.json',destination/'provenance.json'):
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__': main()
