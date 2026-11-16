"""Evaluate each completed common-protocol checkpoint once on the shared masks."""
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
    parser.add_argument('--training-stage',type=Path,action='append',required=True)
    parser.add_argument('--mask-dir',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); child=None
    stages=[read(stage/'jobs.json') for stage in args.training_stage]
    if any(stage is None for stage in stages): raise RuntimeError('Training stage missing job records')
    datasets={stage['dataset'] for stage in stages}; protocols={stage['protocol_id'] for stage in stages}
    if len(datasets)!=1 or len(protocols)!=1: raise RuntimeError('Evaluation controller cannot mix datasets or training protocols')
    dataset=next(iter(datasets)); protocol=next(iter(protocols))
    mask_protocol=read(args.mask_dir/'protocol.json')
    if not mask_protocol or mask_protocol['dataset']!=dataset or mask_protocol['split']!='valid':
        raise RuntimeError('Evaluation masks do not match the training dataset and validation split')
    labels=[f"{job['model']}_{job['seed']}" for stage in stages for job in stage['jobs']]
    if len(labels)!=len(set(labels)): raise RuntimeError('Duplicate model/seed jobs across requested stages')
    def stop(signum,frame):
        if child is not None and child.poll() is None: os.killpg(child.pid,signal.SIGINT)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    while True:
        progress={}; available=[]; failed=[]
        for stage in args.training_stage:
            stage_data=read(stage/'jobs.json')
            if stage_data is None: raise RuntimeError(f'Training stage missing job records: {stage}')
            for job in stage_data['jobs']:
                label=f"{job['model']}_{job['seed']}"
                progress[label]={'status':'waiting_for_training','training_status':job['status']}
                if job['status'] in ('failed','cancelled_after_failure'): failed.append(label)
                if job['status']=='succeeded': available.append((label,job))
        candidates={}
        for path in sorted((ROOT/'result').glob('*/run.json')):
            record=read(path)
            if not record or record.get('evaluation_object')!='publication_fixed_validation_mask_evaluation': continue
            for checkpoint in record.get('checkpoints',[]): candidates[checkpoint['path']]=(path.parent,record)
        ready=[]
        for label,job in available:
            checkpoint=Path(job['run_dir'])/'checkpoints/best.pt'; found=candidates.get(str(checkpoint.resolve()))
            if found:
                folder,record=found; progress[label]={'status':record['status'],'run_dir':str(folder)}
                if record['status'] in ('failed','interrupted'): failed.append(label)
            else: ready.append((label,job,checkpoint))
        temporary=args.output/'evaluations.json.tmp'; temporary.write_text(json.dumps(progress,indent=2)); temporary.replace(args.output/'evaluations.json')
        if failed: raise RuntimeError(f'Training or evaluation failed; inspect preserved runs: {failed}')
        if all(row['status']=='succeeded' for row in progress.values()): break
        if ready:
            label,job,checkpoint=ready[0]
            command=[sys.executable,str(ROOT/'scripts/run_recorded.py'),'--name',f"{protocol}_{dataset}_{label}_fixed_valid",
                '--seed',str(job['seed']),'--mask-seed',str(mask_protocol['mask_seed']),'--split','valid',
                '--evaluation-object','publication_fixed_validation_mask_evaluation',
                '--data',f'data/public/{dataset}/aligned_50.pkl','--data',str(args.mask_dir/'fixed_masks.npz'),
                '--checkpoint',str(checkpoint),'--',sys.executable,'-u',str(ROOT/'scripts/evaluate_publication.py'),
                '--checkpoint',str(checkpoint),'--mask-dir',str(args.mask_dir),'--output','{run_dir}']
            print(f'Starting matched validation evaluation: {label}',flush=True)
            child=subprocess.Popen(command,cwd=ROOT,start_new_session=True)
            if child.wait()!=0: raise RuntimeError(f'Evaluation failed: {label}')
            child=None
        else:
            print('Waiting for remaining training/evaluation jobs; completed predictions retained.',flush=True)
            time.sleep(15)
    print(f'All {len(progress)} shared-mask publication validation runs completed.',flush=True)


if __name__=='__main__': main()
