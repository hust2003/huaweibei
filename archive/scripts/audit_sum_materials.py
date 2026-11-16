"""Fingerprint supplied source materials without modifying them or loading truncated weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    source=Path('/root/autodl-tmp/sum'); rows=[]
    for path in sorted(source.rglob('*')):
        if not path.is_file(): continue
        before=path.stat(); record={'path':str(path.relative_to(source)),'bytes':before.st_size,
                                    'mtime_ns':before.st_mtime_ns,'sha256':digest(path)}
        after=path.stat(); record['stable_during_read']=before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns
        if path.suffix in ('.pt','.zip','.docx'): record['zip_complete']=zipfile.is_zipfile(path)
        rows.append(record)
    with (args.output/'inventory.csv').open('w',newline='',encoding='utf-8') as handle:
        fields=['path','bytes','mtime_ns','sha256','stable_during_read','zip_complete']
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    matched=[]
    for name in ['Multimodal_MSA_Codex_Handoff.md','E26104870011.pdf','E26104870011.docx','s00530-026-02705-z.pdf']:
        a=source/name; b=ROOT/'references'/name
        matched.append({'source':str(a),'reference':str(b),'identical':digest(a)==digest(b)})
    for path in sorted((source/'代码/src').glob('*.py')):
        target=ROOT/'legacy_training/src'/path.name
        if target.exists(): matched.append({'source':str(path),'reference':str(target),'identical':digest(path)==digest(target)})
    report={'status':'source_materials_audited','root':str(source),'files':len(rows),
            'bytes':sum(row['bytes'] for row in rows),'matched_references':matched,
            'incomplete_archives':[row for row in rows if row.get('zip_complete') is False],
            'unstable_files':[row for row in rows if not row['stable_during_read']],
            'note':'Incomplete supplied historical weights are preserved and not used for inference/training. Public research uses original AutoDL pretrained BERT.'}
    (args.output/'material_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('matched_references','incomplete_archives')},ensure_ascii=False,indent=2))
    print('Identical reference/source pairs:',sum(row['identical'] for row in matched),'/',len(matched))
    print('Incomplete supplied archives:',len(report['incomplete_archives']))


if __name__=='__main__': main()
