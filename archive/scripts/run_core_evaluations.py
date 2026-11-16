"""Evaluate each completed A0/A2/A3 checkpoint on the same validation masks once."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    try: return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError): return None


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--training-stage',type=Path,required=True)
    parser.add_argument('--mask-dir',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    keys=[(v,s) for v in ('A0','A2','A3') for s in (1111,1112,1113)]
    progress={f'{v}_{s}':{'status':'waiting_for_checkpoint'} for v,s in keys}; child=None
    def save():
        tmp=args.output/'evaluations.json.tmp'; tmp.write_text(json.dumps(progress,indent=2)); tmp.replace(args.output/'evaluations.json')
    def stop(signum,frame):
        if child is not None and child.poll() is None: os.killpg(child.pid,signal.SIGINT)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    while True:
        training=read(args.training_stage/'jobs.json') or {'jobs':[]}; candidates={}
        for seed in (1111,1112,1113):
            matches=sorted((ROOT/'result').glob(f'*mosi_A0_full_seed{seed}'))
            if matches and (read(matches[-1]/'run.json') or {}).get('status')=='succeeded': candidates[('A0',seed)]=matches[-1]
        for job in training['jobs']:
            if job['status']=='succeeded': candidates[(job['ablation'],job['seed'])]=Path(job['run_dir'])
        ready=[]
        for key in keys:
            label=f'{key[0]}_{key[1]}'
            if key not in candidates: continue
            checkpoint=candidates[key]/'checkpoints/best_joint.pt'; found=None
            for p in sorted((ROOT/'result').glob('*/run.json')):
                r=read(p)
                if not r or r.get('evaluation_object')!='fixed_checkpoint_missingness_and_uncertainty_diagnostics': continue
                if any(row.get('path')==str(checkpoint.resolve()) for row in r.get('checkpoints',[])):
                    found=(p.parent,r)
            if found:
                directory,r=found; progress[label]={'status':r['status'],'run_dir':str(directory)}
                if r['status']=='failed': raise RuntimeError(f'Diagnostic failed: {directory}')
            else: ready.append((key,checkpoint))
        save()
        if all(row['status']=='succeeded' for row in progress.values()): break
        if ready:
            (variant,seed),checkpoint=ready[0]
            command=[sys.executable,str(ROOT/'scripts/run_recorded.py'),'--name',f'mosi_{variant}_seed{seed}_valid_diagnostics',
                     '--seed',str(seed),'--mask-seed','20261115','--split','valid',
                     '--evaluation-object','fixed_checkpoint_missingness_and_uncertainty_diagnostics',
                     '--data','data/public/mosi/aligned_50.pkl','--data',str(args.mask_dir/'fixed_masks.npz'),
                     '--checkpoint',str(checkpoint),'--',sys.executable,'-u',str(ROOT/'scripts/diagnose_research.py'),
                     '--checkpoint',str(checkpoint),'--mask-dir',str(args.mask_dir),'--output','{run_dir}']
            print(f'Starting fixed-mask evaluation: {variant} seed{seed}',flush=True)
            child=subprocess.Popen(command,cwd=ROOT,start_new_session=True)
            if child.wait()!=0: raise RuntimeError(f'Evaluation failed: {variant} seed{seed}')
            child=None
        else:
            stage_run=read(args.training_stage/'run.json') or {}
            if stage_run.get('status') in ('failed','interrupted'): raise RuntimeError('Training stage stopped before all checkpoints became available')
            print('Waiting for remaining checkpoints; completed evaluations retained.',flush=True); time.sleep(20)
    print('All 9 matched validation diagnostic runs completed.',flush=True)


if __name__=='__main__': main()
