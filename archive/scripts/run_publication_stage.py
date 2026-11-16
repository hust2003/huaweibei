"""Bounded parallel common-protocol jobs; preserve each child's full records."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--models',nargs='+',default=['TEXT','LF','P0'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[1111,1112,1113])
    parser.add_argument('--dataset',default='mosi',choices=['mosi','mosei'])
    parser.add_argument('--parallel',type=int,default=2)
    parser.add_argument('--protocol',type=Path,default=ROOT/'research/configs/publication_v1.json')
    parser.add_argument('--trainer',type=Path,default=ROOT/'scripts/train_publication.py')
    parser.add_argument('--extra-data',type=Path,action='append',default=[])
    parser.add_argument('--wait-for-stage',type=Path,action='append',default=[])
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(args.protocol.read_text()); protocol_id=protocol['protocol_id']
    jobs=[{'model':model,'seed':seed,'status':'queued'} for seed in args.seeds for model in args.models]
    children={}; failed=False
    def save():
        temporary=args.output/'jobs.json.tmp'
        temporary.write_text(json.dumps({'protocol_id':protocol_id,'dataset':args.dataset,'jobs':jobs},indent=2))
        temporary.replace(args.output/'jobs.json')
    def stop(signum,frame):
        for child,_ in children.values():
            if child.poll() is None: os.killpg(child.pid,signal.SIGINT)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    save()
    for dependency in args.wait_for_stage:
        while True:
            state=json.loads((dependency/'run.json').read_text())['status']
            if state=='succeeded': break
            if state in ('failed','interrupted'): raise RuntimeError(f'Dependency requires review: {dependency}')
            print(f'Waiting for GPU training capacity: {dependency.name} [{state}]',flush=True)
            time.sleep(20)
    while any(j['status'] in ('queued','running') for j in jobs):
        for key,(child,job) in list(children.items()):
            code=child.poll()
            if code is None: continue
            job.update(status='succeeded' if code==0 else 'failed',exit_code=code)
            matches=sorted((ROOT/'result').glob('*_'+job['name']))
            if matches: job['run_dir']=str(matches[-1])
            del children[key]
            if code: failed=True
            print(f"Finished {job['model']} seed{job['seed']}: {job['status']}",flush=True)
        if failed:
            for job in jobs:
                if job['status']=='queued': job['status']='cancelled_after_failure'
        for job in jobs:
            if job['status']!='queued' or len(children)>=args.parallel or failed: continue
            name=f"{protocol_id}_{args.dataset}_{job['model']}_seed{job['seed']}"; job['name']=name
            command=[sys.executable,str(ROOT/'scripts/run_recorded.py'),'--name',name,'--seed',str(job['seed']),
                '--mask-seed',str(protocol['mask_seed']),'--split','valid',
                '--evaluation-object','publication_common_backbone_validation_selected',
                '--data',f'data/public/{args.dataset}/aligned_50.pkl','--data',str(args.protocol),
                '--checkpoint',str(Path(protocol['text_model'])/'pytorch_model.bin')]
            for extra in args.extra_data: command.extend(['--data',str(extra)])
            command.extend(['--',sys.executable,'-u',str(args.trainer),'--model',job['model'],
                '--seed',str(job['seed']),'--dataset',args.dataset,'--protocol',str(args.protocol),'--output','{run_dir}']
            )
            job.update(status='running',command=command)
            child=subprocess.Popen(command,cwd=ROOT,start_new_session=True)
            children[name]=(child,job); print(f'Started {name}',flush=True)
        save()
        if children: time.sleep(3)
    if failed: raise RuntimeError('One or more training runs failed; see individual logs')
    print(f'All {len(jobs)} common-protocol runs completed.',flush=True)


if __name__=='__main__': main()
