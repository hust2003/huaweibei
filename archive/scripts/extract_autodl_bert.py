"""Stage existing AutoDL BERT archives on the data disk without network access."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*2**20),b''): h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['bert-base-uncased','bert-base-chinese'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    source=Path('/root/autodl-pub/BERT-Pretrain-Model')/(args.model+'.zip')
    target=(ROOT/'data/pretrained'/args.model).resolve()
    if not target.is_relative_to('/root/autodl-tmp'): raise RuntimeError('Data disk required')
    if target.exists(): raise FileExistsError(f'Already staged; inspect provenance instead: {target}')
    target.mkdir(parents=True)
    manifest={'source':str(source),'source_sha256':sha(source),'network_used':False,
              'purpose':'Original pretrained public model, no competition/task fine-tuning','files':[]}
    with zipfile.ZipFile(source) as archive:
        for item in archive.infolist():
            name=Path(item.filename).name
            if name not in ['pytorch_model.bin','config.json','bert_config.json','vocab.txt','tokenizer_config.json','special_tokens_map.json']: continue
            if (target/name).exists(): raise RuntimeError('Duplicate BERT asset in archive')
            with archive.open(item) as inp,(target/name).open('xb') as out: shutil.copyfileobj(inp,out,8*2**20)
            manifest['files'].append({'name':name,'bytes':(target/name).stat().st_size,'sha256':sha(target/name)})
    cfg_path=target/'config.json'
    config=json.loads((cfg_path if cfg_path.exists() else target/'bert_config.json').read_text())
    config['model_type']='bert'; config['architectures']=['BertModel']
    cfg_path.write_text(json.dumps(config,indent=2))
    manifest.update(config_generation='Original architecture configuration plus model_type=bert and architectures=BertModel',
                    effective_config_sha256=sha(cfg_path),path=str(target),status='existing_autodl_archive_staged')
    for p in [target/'provenance.json',args.output/'provenance.json']:
        p.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Staged {args.model} from existing AutoDL archive to {target}; no download',flush=True)
    print(f"layers={config['num_hidden_layers']}, hidden_size={config['hidden_size']}",flush=True)


if __name__=='__main__': main()
