from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--csv',required=True); ap.add_argument('--importance-dir',required=True); ap.add_argument('--out',required=True); args=ap.parse_args()
    d=pd.read_csv(args.csv,dtype={'id':str}); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); imp=Path(args.importance_dir)
    for _,r in d.iterrows():
        sid=str(r.id); fig=plt.figure(figsize=(11,7)); gs=fig.add_gridspec(3,2,height_ratios=[.8,1,1])
        ax=fig.add_subplot(gs[0,:]); ax.axis('off'); ax.text(.01,.85,f"Sample {sid} | {r.pred_label} | intensity={r.pred_regression:.3f}",fontsize=15,weight='bold'); ax.text(.01,.55,f"Main modality: {r.main_modality} | contribution T/A/V = {r.contribution_text:.2%}/{r.contribution_audio:.2%}/{r.contribution_vision:.2%}",fontsize=11); ax.text(.01,.18,str(r.raw_text)[:320],fontsize=10,wrap=True)
        ax2=fig.add_subplot(gs[1,0]); ax2.bar(['Text','Audio','Vision'],[abs(r.shapley_text),abs(r.shapley_audio),abs(r.shapley_vision)]); ax2.set_title('Absolute Shapley contribution')
        ax3=fig.add_subplot(gs[1,1]);
        kpath=str(r.get('keyframe_path','')) if hasattr(r,'get') else ''
        if kpath and Path(kpath).exists():
            img=plt.imread(kpath); ax3.imshow(img); ax3.axis('off'); ax3.set_title('Key visual frame (approx.)')
        else:
            ax3.bar(['Negative','Neutral','Positive'],[r.p_negative,r.p_neutral,r.p_positive]); ax3.set_ylim(0,1); ax3.set_title('Predicted class probabilities')
        ax4=fig.add_subplot(gs[2,:]);
        for m in ['text','audio','vision']:
            p=imp/f'{sid}_{m}.npy'
            if p.exists(): ax4.plot(np.load(p),label=m)
        ax4.set(xlabel='Aligned sequence position',ylabel='Occlusion importance',title='Local evidence importance'); ax4.legend(); ax4.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/f'explanation_card_{sid}.png',dpi=220,bbox_inches='tight'); plt.close(fig)
if __name__=='__main__': main()
