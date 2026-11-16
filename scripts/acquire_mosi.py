"""Fetch official MMSA features onto the data disk, checking provider SHA-256."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
from download_progress import download

ROOT=Path(__file__).resolve().parents[1]
EXPECTED='d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9'
MOSI_FOLDER='1FI85tx0YNAq5dc6gNfsw4lLwS4Dy8pZL'
DATASETS={
    'mosi':{'folder':MOSI_FOLDER,'filename':'aligned_50.pkl','sha256':EXPECTED,'label':'MOSI'},
    'mosei':{'folder':'1umLIjIlL8Y1oWYzU2L6UyPTHFQx7RREB','filename':'aligned_50.pkl',
             'sha256':'45eccfb748a87c80ecab9bfac29582e7b1466bf6605ff29d3b338a75120bf791','label':'MOSEI'},
    'ch_sims':{'folder':'1oplJ15kdS_OK0wHXycI8p77jnmwAHhbG','filename':'unaligned_39.pkl',
               'sha256':'c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f','label':'CH-SIMS'},
}


def folder_entries(session,folder_id,output,label):
    url=f'https://drive.google.com/drive/folders/{folder_id}'
    response=session.get(url,timeout=(10,30)); response.raise_for_status()
    (output/f'{label}.html').write_text(response.text,encoding='utf-8')
    match=re.search(r"window\['_DRIVE_ivd'\] = '(.*?)';",response.text)
    if not match: raise RuntimeError('Public Drive folder listing not found')
    decoded=re.sub(r'\\x([0-9a-fA-F]{2})',lambda m:chr(int(m.group(1),16)),match.group(1))
    data=json.loads(decoded.replace("\\'","'"))
    entries=[{'id':row[0],'name':row[2],'mime':row[3]} for row in data[0]]
    print(f'{label}: {entries}',flush=True)
    return entries


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',choices=list(DATASETS),default='mosi')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    spec=DATASETS[args.dataset]
    session=requests.Session()
    entries=folder_entries(session,spec['folder'],args.output,args.dataset+'_folder')
    processed=next(row for row in entries if row['name'].lower()=='processed')
    features=folder_entries(session,processed['id'],args.output,args.dataset+'_processed')
    feature=next(row for row in features if row['name']==spec['filename'])
    destination=ROOT/'data/public'/args.dataset/spec['filename']
    if not destination.resolve().is_relative_to(Path('/root/autodl-tmp')):
        raise RuntimeError('Public downloads must resolve to the authorized /root/autodl-tmp data disk')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists(): raise FileExistsError(f'Preserve existing data: {destination}')
    source=f"https://drive.google.com/uc?id={feature['id']}&export=download"
    provenance={'dataset':spec['label'],'provider':'MMSA/thuiar','provider_readme':'https://github.com/thuiar/MMSA#2-datasets',
                'source_url':source,'file_id':feature['id'],'expected_sha256':spec['sha256'],
                'acquired_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                'license_note':'Provider public feature download; dataset-specific usage terms still require review before publication.'}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    response=session.get(source,stream=True,timeout=(10,45)); response.raise_for_status()
    if 'text/html' in response.headers.get('Content-Type',''):
        html=response.text; (args.output/'download_confirmation.html').write_text(html,encoding='utf-8')
        soup=BeautifulSoup(html,'html.parser'); form=soup.find('form')
        if form is None: raise RuntimeError('Drive download returned HTML without a download confirmation form')
        action=form.get('action'); params={tag['name']:tag.get('value','') for tag in form.find_all('input') if tag.get('name')}
        response=session.get(action,params=params,stream=True,timeout=(10,45)); response.raise_for_status()
    if 'text/html' in response.headers.get('Content-Type',''):
        raise RuntimeError('Drive returned HTML instead of the feature file')
    partial,parts=download(response,destination,args.output,spec['label'])
    digest=hashlib.sha256(); size=partial.stat().st_size
    with partial.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''): digest.update(chunk)
    actual=digest.hexdigest(); provenance.update(bytes=size,actual_sha256=actual)
    if actual!=spec['sha256']:
        (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        raise RuntimeError(f'Official {spec["label"]} SHA-256 mismatch: {actual}')
    partial.rename(destination)
    if parts.exists():
        import shutil
        shutil.rmtree(parts)
    provenance.update(status='downloaded_sha256_verified',path=str(destination.resolve()))
    for path in (args.output/'provenance.json',destination.parent/'provenance.json'):
        path.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    progress_path=args.output/'download_progress.json'
    progress=json.loads(progress_path.read_text()); progress['status']='downloaded_sha256_verified'
    progress_path.write_text(json.dumps(progress,indent=2),encoding='utf-8')
    print(json.dumps(provenance,indent=2),flush=True)


if __name__=='__main__': main()
