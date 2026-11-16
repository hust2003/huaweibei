"""Record availability of primary public-data and pretrained-model sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import requests


SOURCES={
    'mmsa_readme':'https://raw.githubusercontent.com/thuiar/MMSA/master/README.md',
    'mmsa_drive':'https://drive.google.com/drive/folders/1A2S4pqCHryGmiqnNSPLv7rEg63WvjCSk',
    'bert_large_config':'https://huggingface.co/google-bert/bert-large-uncased/resolve/main/config.json',
}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)

    def fetch(item):
        name,url=item
        row={'source':name,'url':url,'accessed_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
        try:
            response=requests.get(url,timeout=(10,20))
            body=response.content
            path=args.output/(name+('.json' if name.endswith('config') else '.html' if name.endswith('drive') else '.md'))
            path.write_bytes(body)
            row.update(http_status=response.status_code,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),
                       resolved_url=response.url,content_type=response.headers.get('Content-Type'),
                       snapshot=str(path),available=response.ok)
        except requests.RequestException as error:
            row.update(available=False,error=str(error))
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(fetch,SOURCES.items()))
    result={'status':'sources_probed','sources':rows,
            'public_dataset_downloaded':False,'original_pretrained_weights_downloaded':False,
            'note':'HTTP availability checks only. Dataset files, licenses, split IDs and original weights still require validation.'}
    (args.output/'source_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
