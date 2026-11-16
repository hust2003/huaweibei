"""Move large project inputs to the authorized AutoDL data disk, verifying copies."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def relocate(source,destination):
    if source.is_symlink():
        if source.resolve()!=destination.resolve(): raise RuntimeError(f'Unexpected symlink: {source}')
        return {'source':str(source),'destination':str(destination),'status':'already_linked'}
    if destination.exists(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    print(f'Copying and verifying {source} -> {destination}',flush=True)
    shutil.copytree(source,destination,symlinks=True)
    checked=[]
    for path in source.rglob('*'):
        if not path.is_file(): continue
        target=destination/path.relative_to(source)
        original_hash=digest(path)
        if not target.is_file() or path.stat().st_size!=target.stat().st_size or original_hash!=digest(target):
            raise RuntimeError(f'Migration verification failed: {path}')
        checked.append({'path':str(path.relative_to(source)),'bytes':path.stat().st_size,'sha256':original_hash})
    backup=source.with_name(source.name+'.storage_move_backup')
    if backup.exists(): raise FileExistsError(backup)
    source.rename(backup)
    try:
        source.symlink_to(destination,target_is_directory=True)
    except Exception:
        backup.rename(source)
        raise
    shutil.rmtree(backup)
    return {'source':str(source),'destination':str(destination),'status':'verified_and_linked','files':checked}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--results-only',action='store_true')
    args=parser.parse_args(); args.target.mkdir(parents=True,exist_ok=True)
    if args.results_only:
        record=relocate(ROOT/'result',args.target/'result')
        record['command']='.venv/bin/python scripts/relocate_storage.py --target /root/autodl-tmp/expp --output '+str(args.output)+' --results-only'
        (args.output/'results_relocation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2),flush=True)
        return
    args.output.mkdir(parents=True,exist_ok=True)
    record={'started_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'actions':[]}
    downloaded=ROOT/'data/pretrained/bert-large-uncased'
    if downloaded.exists():
        provenance=json.loads((downloaded/'provenance.json').read_text())
        if provenance.get('repo_id')!='google-bert/bert-large-uncased': raise RuntimeError('Unexpected downloaded model identity')
        removed=sum(p.stat().st_size for p in downloaded.rglob('*') if p.is_file())
        shutil.rmtree(downloaded)
        record['actions'].append({'action':'deleted_user_authorized_downloaded_bert_copy','path':str(downloaded),'bytes':removed})
        print(f'Deleted redundant downloaded BERT: {removed} bytes',flush=True)
    for relative in ('data','legacy_inference/weights'):
        record['actions'].append(relocate(ROOT/relative,args.target/relative))
    archive=Path('/root/autodl-pub/BERT-Pretrain-Model/bert-large-uncased.zip')
    target=ROOT/'data/pretrained/bert-large-uncased'
    target.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        for name in ('bert_config.json','vocab.txt','pytorch_model.bin'):
            with z.open('bert-large-uncased/'+name) as source, (target/name).open('xb') as output:
                shutil.copyfileobj(source,output,8*1024*1024)
    cfg=json.loads((target/'bert_config.json').read_text()); cfg['model_type']='bert'
    (target/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    provenance={'source_type':'AutoDL_public_pretrained_archive','source':str(archive),'source_sha256':digest(archive),
                'model':'bert-large-uncased','path':str(target.resolve()),
                'files':[{'name':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(target.iterdir()) if p.is_file()],
                'adaptation':'Copied original bert_config.json to config.json and added model_type=bert; original configuration retained.'}
    (target/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    record['actions'].append(provenance)
    record.update(status='storage_prepared',ended_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    (args.output/'storage.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Data and original competition weights verified on data disk; AutoDL BERT extracted there without downloading.',flush=True)


if __name__=='__main__': main()
