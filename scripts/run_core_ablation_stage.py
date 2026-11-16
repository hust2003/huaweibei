"""Run the six frozen A2/A3 MOSI jobs with two independent GPU processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    jobs=[{'ablation':variant,'seed':seed,'status':'queued'} for seed in (1111,1112,1113) for variant in ('A2','A3')]
    lock=threading.Lock(); cancelled=threading.Event(); active={}
    def save():
        temporary=args.output/'jobs.json.tmp'
        temporary.write_text(json.dumps({'jobs':jobs,'concurrency':2,'test_evaluated':False},indent=2),encoding='utf-8')
        temporary.replace(args.output/'jobs.json')
    save()
    def stop(signum,frame):
        cancelled.set()
        with lock:
            processes=list(active.values())
        for process in processes:
            if process.poll() is None: os.killpg(process.pid,signal.SIGINT)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)

    def execute(job):
        name=f"mosi_{job['ablation']}_full_seed{job['seed']}"
        command=[sys.executable,str(ROOT/'scripts/run_recorded.py'),'--name',name,
                 '--seed',str(job['seed']),'--mask-seed','20261115','--split','valid',
                 '--evaluation-object','retrained_ablation_validation_selected',
                 '--data','data/public/mosi/aligned_50.pkl',
                 '--checkpoint','data/pretrained/bert-large-uncased/pytorch_model.bin','--',
                 sys.executable,'-u',str(ROOT/'scripts/train_mosi.py'),'--ablation',job['ablation'],
                 '--seed',str(job['seed']),'--checkpoint-format','compact','--output','{run_dir}']
        if cancelled.is_set(): return
        with lock:
            job.update(status='running',command=command); save()
        process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,bufsize=1,start_new_session=True)
        with lock: active[name]=process
        for line in process.stdout:
            if line.startswith('RUN_DIR='):
                with lock:
                    job['run_dir']=line.strip().split('=',1)[1]; save()
            print(f'[{name}] {line.rstrip()}',flush=True)
        code=process.wait()
        with lock:
            active.pop(name,None); job.update(status='succeeded' if code==0 else 'failed',exit_code=code); save()
        if code!=0: cancelled.set()
        return code

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(execute,job) for job in jobs]
        for future in as_completed(futures): future.result()
    complete=all(job['status']=='succeeded' for job in jobs)
    print('Core paired ablation stage:', 'completed' if complete else 'incomplete',flush=True)
    if not complete: raise SystemExit('Inspect jobs.json and child logs; completed runs retained')


if __name__=='__main__': main()
