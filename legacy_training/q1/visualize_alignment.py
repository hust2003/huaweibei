from __future__ import annotations
import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt


def _save(fig,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(path,dpi=240,bbox_inches='tight'); plt.close(fig)

def _split(d):
    for k in ('test','train','valid'):
        if k in d and isinstance(d[k],dict): return d[k]
    return d

def _sample_index(s,selector):
    ids=[str(x) for x in s.get('id',[])]
    if selector and selector in ids: return ids.index(selector)
    # choose a middle-length sample to avoid a pathological tiny/huge example
    if 'text_lengths' in s:
        a=np.asarray(s['text_lengths']).reshape(-1); return int(np.argsort(a)[len(a)//2])
    return 0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--normalized',required=True); ap.add_argument('--raw',default=None); ap.add_argument('--out',required=True); ap.add_argument('--sample-id',default=None); args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    with open(args.normalized,'rb') as f: s=_split(pickle.load(f))
    i=_sample_index(s,args.sample_id); sid=str(s.get('id',['sample'])[i])
    feats={m:np.asarray(s[m][i],float) for m in ('text','audio','vision') if m in s}
    valid=50
    if 'text_lengths' in s: valid=min(50,int(np.asarray(s['text_lengths']).reshape(-1)[i]))
    x=np.arange(50)
    fig,ax=plt.subplots(figsize=(10,5.2))
    for m,a in feats.items():
        norm=np.linalg.norm(a,axis=-1); z=(norm-np.nanmean(norm[:max(valid,1)]))/(np.nanstd(norm[:max(valid,1)])+1e-8); ax.plot(x,z,label=m.capitalize(),linewidth=1.8)
    ax.axvspan(valid-0.5,49.5,alpha=.12,label='Padding region' if valid<50 else None); ax.set(xlabel='Aligned sequence position',ylabel='Standardized feature magnitude',title=f'Typical aligned sample: {sid}'); ax.grid(alpha=.2); ax.legend(); _save(fig,out/'typical_alignment_overview.png')
    for m,a in feats.items():
        k=min(32,a.shape[-1]); fig,ax=plt.subplots(figsize=(11,5)); im=ax.imshow(a[:valid,:k].T,aspect='auto',interpolation='nearest'); ax.set(xlabel='Aligned position',ylabel=f'{m} feature dimension (first {k})',title=f'{m.capitalize()} feature heatmap — {sid}'); fig.colorbar(im,ax=ax); _save(fig,out/f'typical_{m}_feature_heatmap.png')

    # Dataset-level effective-length distributions for report reproducibility.
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    plotted=False
    for key,label in [('text_lengths','Text'),('audio_lengths','Audio'),('vision_lengths','Vision')]:
        if key in s:
            vals=np.asarray(s[key]).reshape(-1); ax.hist(vals,bins=np.arange(0,52,2),alpha=.45,label=label); plotted=True
    if plotted:
        ax.set(xlabel='Effective aligned length (max 50)',ylabel='Samples',title='Effective-length distribution after standardization'); ax.legend(); _save(fig,out/'effective_length_distribution.png')
    else:
        plt.close(fig)
    # Attempt to export actual word-level aligner timestamps retained by MMSA-FET.
    if args.raw:
        try:
            with open(args.raw,'rb') as f: r=_split(pickle.load(f))
            rids=[str(x) for x in r.get('id',[])]; j=rids.index(sid) if sid in rids else i
            aligns=r.get('align')
            if aligns is not None:
                al=aligns[j]
                if isinstance(al,np.ndarray) and al.dtype==object: al=al.tolist()
                if isinstance(al,list) and al:
                    rows=[]
                    for k,item in enumerate(al):
                        if isinstance(item,dict): rows.append({'position':k,'word':item.get('word',item.get('text','')),'start_sec':item.get('start'),'end_sec':item.get('end')})
                    if rows:
                        ad=pd.DataFrame(rows); ad.to_csv(out/'typical_alignment_timestamps.csv',index=False)
                        fig,ax=plt.subplots(figsize=(11,max(4,min(8,len(ad)*.28))))
                        for _,rr in ad.iterrows():
                            if pd.notna(rr.start_sec) and pd.notna(rr.end_sec): ax.barh(int(rr.position),float(rr.end_sec)-float(rr.start_sec),left=float(rr.start_sec)); ax.text(float(rr.start_sec),int(rr.position),str(rr.word)[:18],va='center',fontsize=8)
                        ax.invert_yaxis(); ax.set(xlabel='Time (s)',ylabel='Word/aligned position',title=f'Word-level alignment timeline — {sid}'); _save(fig,out/'typical_word_timeline.png')
        except Exception as e: (out/'alignment_visualization_warning.txt').write_text(str(e),encoding='utf-8')
    print('Saved typical alignment visualizations for',sid,'to',out)
if __name__=='__main__': main()
