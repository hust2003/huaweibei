"""Fetch primary PDFs for private method review, with progress and file hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'data/external/tools/python'))
import pypdf

PAPERS=[('EASE_2026','https://aclanthology.org/2026.findings-acl.260.pdf'),
        ('TAME_2026_preprint','https://arxiv.org/pdf/2610.27571')]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); records=[]
    for name,url in PAPERS:
        folder=(ROOT/'data/external/papers'/name).resolve()
        if not folder.is_relative_to('/root/autodl-tmp'): raise RuntimeError('Data disk required')
        folder.mkdir(parents=True,exist_ok=True); target=folder/'paper.pdf'
        record={'name':name,'source':url,'pypdf_version':pypdf.__version__}
        try:
            if not target.exists():
                start=time.monotonic(); last=start; count=0; previous=0
                temporary=folder/'paper.pdf.part'
                with requests.get(url,stream=True,timeout=(15,60)) as response:
                    response.raise_for_status()
                    with temporary.open('wb') as handle:
                        for block in response.iter_content(256*1024):
                            if not block: continue
                            count+=len(block)
                            if count>60*2**20: raise RuntimeError('Unexpected PDF larger than 60MiB')
                            handle.write(block); now=time.monotonic()
                            if now-last>=5:
                                print(f'[{name}] {count/1e6:.2f} MB, {(count-previous)/(now-last)/1e6:.2f} MB/s',flush=True)
                                last=now; previous=count
                if not temporary.read_bytes()[:1024].lstrip().startswith(b'%PDF'): raise RuntimeError('Response is not a PDF')
                temporary.replace(target)
                print(f'[{name}] {count/1e6:.2f} MB at mean {count/max(time.monotonic()-start,.001)/1e6:.2f} MB/s',flush=True)
            reader=pypdf.PdfReader(target)
            text='\n'.join(f'\n=== PAGE {i+1} ===\n'+(page.extract_text() or '') for i,page in enumerate(reader.pages))
            (folder/'text.txt').write_text(text,encoding='utf-8')
            record.update(status='primary_pdf_staged_text_extracted_not_yet_full_review',pages=len(reader.pages),
                bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                path=str(target),text_characters=len(text))
            (folder/'provenance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
            print(f'{name}: {len(reader.pages)} pages, {len(text)} extracted characters',flush=True)
        except Exception as error:
            record.update(status='retrieval_requires_review',error=str(error)); print(f'{name}: {error}',flush=True)
        records.append(record)
        (args.output/'papers.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    if any(row['status']=='retrieval_requires_review' for row in records): raise RuntimeError('Paper retrieval incomplete')


if __name__=='__main__': main()
