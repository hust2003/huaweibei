from __future__ import annotations
import argparse
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset-dir',required=True); ap.add_argument('--out',required=True); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--config',default='aligned'); args=ap.parse_args()
    try:
        from MSA_FET import run_dataset
    except ImportError as e:
        raise SystemExit('MMSA-FET not installed. Run: pip install MMSA-FET && python -m MSA_FET install') from e
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    run_dataset(config=args.config,dataset_dir=args.dataset_dir,out_file=args.out,num_workers=args.workers,padding_value='zero',padding_location='end')
    print('Feature file:',args.out)
if __name__=='__main__': main()
