"""Measure competition/public MOSEI overlap; never reuse competition weights for public runs."""
import argparse
import csv
import json
from pathlib import Path
import pickle

ROOT=Path(__file__).resolve().parents[1]


def read_ids(path):
    with path.open('rb') as handle: data=pickle.load(handle)
    samples={s:{item.decode('utf-8') if isinstance(item,bytes) else str(item) for item in data[s]['id']}
             for s in ('train','valid','test')}
    return samples,{s:{item.split('$_$')[0] for item in ids} for s,ids in samples.items()}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    competition,competition_videos=read_ids(ROOT/'data/competition_aligned_50.pkl')
    public,public_videos=read_ids(ROOT/'data/public/mosei/aligned_50.pkl')
    rows=[]
    for a in ('train','valid','test'):
        for b in ('train','valid','test'):
            rows.append({'competition_split':a,'public_mosei_split':b,
                         'exact_sample_ids':len(competition[a]&public[b]),
                         'source_video_prefixes':len(competition_videos[a]&public_videos[b])})
    with (args.output/'overlap.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result={'status':'overlap_measured','rows':rows,
            'public_policy':'Public experiments initialize only from original pretrained models, never competition checkpoints. Preserve official public splits.',
            'note':'Overlap audit only, no filtering, training or model evaluation.'}
    (args.output/'overlap.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
