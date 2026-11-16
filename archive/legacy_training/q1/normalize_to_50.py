from __future__ import annotations
import argparse,pickle
from pathlib import Path
import numpy as np

def pad50(x):
    x=np.asarray(x); n=x.shape[0]
    if n>=50: return x[:50],min(n,50)
    z=np.zeros((50-n,)+x.shape[1:],dtype=x.dtype); return np.concatenate([x,z],0),n

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); args=ap.parse_args()
    with open(args.input,'rb') as f:d=pickle.load(f)
    for split in list(d):
        if not isinstance(d[split],dict): continue
        s=d[split]
        for key,lenkey in [('text','text_lengths'),('audio','audio_lengths'),('vision','vision_lengths')]:
            if key in s:
                arr=[]; lens=[]
                for x in s[key]: y,n=pad50(x); arr.append(y); lens.append(n)
                s[key]=np.asarray(arr); s[lenkey]=np.asarray(lens)
        if 'text_bert' in s:
            arr=[]
            for x in s['text_bert']:
                x=np.asarray(x)
                if x.shape[-1]>=50: y=x[...,:50]
                else: y=np.pad(x,[(0,0),(0,50-x.shape[-1])])
                arr.append(y)
            s['text_bert']=np.asarray(arr)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with open(args.output,'wb') as f:pickle.dump(d,f,pickle.HIGHEST_PROTOCOL)
    print('Saved',args.output)
if __name__=='__main__': main()
