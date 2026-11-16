"""Benchmark lossless storage using an existing trained model; preserve its source."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import torch
from msa.checkpoint import load_research_checkpoint
from msa.checkpoint_codec import encode_file,decode_payload
from msa.data import AlignedDataset,collate_batch
from msa.factory import build_model
from msa.utils import move_to_device


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    cpu_before=torch.random.get_rng_state().clone()
    destination=args.output/'lossless_bert_xor.pt'
    report=encode_file(args.source,destination,ROOT/'data/pretrained/bert-base-uncased/pytorch_model.bin')
    assert torch.equal(cpu_before,torch.random.get_rng_state())
    source=torch.load(args.source,map_location='cpu',weights_only=True)
    restored=decode_payload(torch.load(destination,map_location='cpu',weights_only=True))
    assert source['state_dict'].keys()==restored['state_dict'].keys()
    for key,value in source['state_dict'].items(): assert torch.equal(value,restored['state_dict'][key]),key
    report.update(state_bitwise_equal=True,cpu_rng_unchanged=True)
    model,_=load_research_checkpoint(args.source,'cuda'); ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','valid')
    batch=move_to_device(collate_batch([ds[i] for i in range(16)]),torch.device('cuda'))
    with torch.inference_mode(): before=model(batch)['regression'].cpu()
    del model; torch.cuda.empty_cache()
    cfg=dict(restored['config']); cfg['gradient_checkpointing']=False
    model=build_model(cfg,checkpoint_state=restored['state_dict']).cuda().eval()
    with torch.inference_mode(): after=model(batch)['regression'].cpu()
    delta=float((before-after).abs().max()); assert delta<1e-5,delta
    report.update(prediction_max_delta=delta,optimizer_updates=0,test_evaluated=False,
                  note='Prototype storage verification; original checkpoint retained. Not yet enabled for running cohorts.')
    (args.output/'codec_validation.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
