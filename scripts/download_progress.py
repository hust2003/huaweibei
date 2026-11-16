"""Resumable HTTP ranges with measured progress; falls back to a single stream."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import threading
import time
from zoneinfo import ZoneInfo

import requests


def download(response,destination,output,label,connections=8):
    destination=Path(destination); output=Path(output)
    start=time.monotonic(); last=start; last_bytes=0; received=0; lock=threading.Lock()
    total=int(response.headers.get('Content-Length','0')) or None
    url=response.url
    range_supported=False
    try:
        with requests.get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=(10,30)) as probe:
            match=re.fullmatch(r'bytes 0-0/(\d+)',probe.headers.get('Content-Range',''))
            if probe.status_code==206 and match:
                total=int(match.group(1)); range_supported=True
    except requests.RequestException:
        pass
    print(f'[{label}] total={total/1e6 if total else "unknown"} MB; range_supported={range_supported}; connections={connections if range_supported else 1}',flush=True)

    def progress(increment=0,force=False,status='downloading'):
        nonlocal received,last,last_bytes
        with lock:
            received+=increment; current=time.monotonic()
            if not force and current-last<5: return
            instant=(received-last_bytes)/max(current-last,1e-6)
            average=received/max(current-start,1e-6)
            eta=(total-received)/average if total and average>0 else None
            record={'dataset':label,'status':status,'path':str(destination.resolve()),
                    'timestamp':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    'bytes_received':received,'total_bytes':total,
                    'percent':100*received/total if total else None,
                    'instant_MB_per_second':instant/1e6,'average_MB_per_second':average/1e6,
                    'elapsed_seconds':current-start,'eta_seconds':eta,
                    'connections':connections if range_supported else 1}
            temporary=output/'download_progress.json.tmp'
            temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(output/'download_progress.json')
            size=f'{received/1e6:.1f}/{total/1e6:.1f} MB ({100*received/total:.1f}%)' if total else f'{received/1e6:.1f} MB'
            eta_text=f'{eta/60:.1f} min' if eta is not None else '?'
            print(f'[{label}] {size} | now {instant/1e6:.2f} MB/s | avg {average/1e6:.2f} MB/s | ETA {eta_text}',flush=True)
            last=current; last_bytes=received

    partial=destination.with_suffix(destination.suffix+'.partial')
    parts=destination.with_suffix(destination.suffix+'.parts')
    progress(force=True)
    try:
        if range_supported:
            response.close(); parts.mkdir(parents=True,exist_ok=True)
            block=32*1024*1024
            spans=[(i,offset,min(offset+block-1,total-1)) for i,offset in enumerate(range(0,total,block))]

            def fetch(span):
                index,first,last_byte=span; size=last_byte-first+1
                part=parts/f'{index:05d}.part'
                if part.exists() and part.stat().st_size==size:
                    progress(size); return part
                temp=part.with_suffix('.partial')
                for attempt in range(4):
                    delivered=0
                    try:
                        with requests.get(url,headers={'Range':f'bytes={first}-{last_byte}'},stream=True,timeout=(15,60)) as r:
                            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {first}-{last_byte}/{total}':
                                raise RuntimeError(f'Range response mismatch for block {index}: HTTP {r.status_code}')
                            with temp.open('wb') as handle:
                                for chunk in r.iter_content(256*1024):
                                    if chunk: handle.write(chunk); delivered+=len(chunk); progress(len(chunk))
                        if delivered!=size: raise RuntimeError(f'Incomplete block {index}: {delivered}/{size}')
                        temp.replace(part); return part
                    except Exception:
                        progress(-delivered)
                        if attempt==3: raise
                        time.sleep(min(2**attempt,4))
                raise RuntimeError('Unreachable')

            with ThreadPoolExecutor(max_workers=connections) as pool:
                futures=[pool.submit(fetch,span) for span in spans]
                for future in as_completed(futures): future.result()
            print(f'[{label}] Assembling verified-length blocks on the data disk',flush=True)
            with partial.open('wb') as assembled:
                for index,_,_ in spans:
                    with (parts/f'{index:05d}.part').open('rb') as handle: shutil.copyfileobj(handle,assembled,8*1024*1024)
        else:
            with partial.open('wb') as handle:
                for chunk in response.iter_content(256*1024):
                    if chunk: handle.write(chunk); progress(len(chunk))
            response.close()
        if total is not None and partial.stat().st_size!=total:
            raise RuntimeError(f'Download length mismatch: {partial.stat().st_size}/{total}')
        progress(force=True,status='download_complete_awaiting_sha256')
        return partial,parts
    except BaseException:
        progress(force=True,status='interrupted_or_failed')
        raise
