"""Retire only reproducible zero-update validation copies after successful checks."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'research'))
import torch
from msa.checkpoint import fingerprint


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True); rows=[]
    for path in sorted((ROOT/'result').glob('*/*roundtrip.pt')):
        if path.stat().st_size<100*1024**2: continue
        record=json.loads((path.parent/'run.json').read_text()); checks_path=path.parent/'checks.json'
        if record['status']!='succeeded' or not checks_path.exists(): continue
        checks=json.loads(checks_path.read_text())
        if checks.get('optimizer_updates')!=0 or checks.get('checkpoint_state_bitwise_equal') is not True: continue
        if not path.resolve().is_relative_to((ROOT/'result').resolve()): raise RuntimeError('Outside result data disk')
        payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if payload.get('epoch')!=0 or payload.get('optimizer') or payload.get('optimizer_state_dict'):
            raise RuntimeError('Refusing to retire a nonzero-update or optimizer-bearing checkpoint')
        del payload
        rows.append({**fingerprint(path),'checks':fingerprint(checks_path),
            'kind':'generated_zero_optimizer_update_engineering_roundtrip',
            'retention':'Source snapshot, commands, successful state/prediction checks and hashes retained; regenerate by recorded validation command. No trained model, user data or failed-run artifact removed.',
            'removed':False})
    manifest=args.output/'retirement_manifest.json'
    manifest.write_text(json.dumps(rows,indent=2))
    if args.apply:
        for row in rows:
            if fingerprint(row['path'])!={key:row[key] for key in ['path','bytes','sha256']}: raise RuntimeError('File changed after review')
            Path(row['path']).unlink();row.update(removed=True,removed_at=datetime.now(timezone.utc).isoformat())
            manifest.write_text(json.dumps(rows,indent=2))
    print(json.dumps({'apply':args.apply,'files':len(rows),'bytes':sum(x['bytes'] for x in rows),
        'manifest':str(manifest),'removed':sum(x['removed'] for x in rows)},indent=2),flush=True)


if __name__=='__main__':main()
