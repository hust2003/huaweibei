"""Offline single-checkpoint validation, preserving the historical model's semantics."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"legacy_inference"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"data"/"competition_aligned_50.pkl")
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"legacy_inference"/"weights"/"seed_1111"/"best_joint.pt")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--limit",type=int,default=0,help="0 = full validation; 8 = small forward smoke test")
    parser.add_argument("--seed",type=int,default=1111)
    parser.add_argument("--output",type=Path,required=True,help="A new result/ run directory")
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, Subset
    from src.data import AlignedDataset, collate_batch
    from src.model import HighAccuracyMSA
    from src.metrics import compute_metrics
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    # Use the bundled model's from_config construction: all trained BERT weights are in ckpt.
    # Load on CPU first so checkpoint + instantiated model do not both occupy the GPU.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    historical_metrics = dict(ckpt.get("metrics", {}))
    checkpoint_epoch = ckpt.get("epoch")
    cfg = dict(ckpt["config"])
    cfg.update(text_model=str(ROOT/"legacy_inference"/"hf"/"bert-large-uncased"),
               local_files_only=True,hf_cache_dir=None,gradient_checkpointing=False)
    (args.output/"config.json").write_text(json.dumps({"runtime_config":cfg,
        "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "checkpoint_epoch":checkpoint_epoch},ensure_ascii=False,indent=2),encoding="utf-8")
    print("Constructing offline model and strictly loading checkpoint",flush=True)
    model = HighAccuracyMSA(cfg)
    model.load_state_dict(ckpt["state_dict"],strict=True)
    del ckpt
    model.to(args.device).eval()
    parameter_count=sum(p.numel() for p in model.parameters())
    if args.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    dataset = AlignedDataset(args.data,"valid")
    full_count = len(dataset)
    if args.limit > 0:
        dataset = Subset(dataset,range(min(args.limit,len(dataset))))
    loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate_batch)
    started=time.perf_counter(); rows=[]
    with torch.inference_mode():
        for step,batch in enumerate(loader,1):
            inputs={k:(v.to(args.device) if torch.is_tensor(v) else v) for k,v in batch.items()}
            output=model(inputs)
            probs=output["probs"].cpu().numpy(); pred_reg=output["regression"].cpu().numpy()
            if not np.isfinite(probs).all() or not np.isfinite(pred_reg).all():
                raise RuntimeError("Non-finite model outputs")
            for i,sid in enumerate(batch["id"]):
                rows.append({"id":sid,"true_class":int(batch["classification"][i]),
                             "true_regression":float(batch["regression"][i]),
                             "pred_class":int(probs[i].argmax()),"pred_regression":float(pred_reg[i]),
                             "p_negative":float(probs[i,0]),"p_neutral":float(probs[i,1]),"p_positive":float(probs[i,2])})
            if step%10==0 or step==len(loader): print(f"Evaluated {len(rows)}/{len(dataset)} validation samples",flush=True)
    if args.device.startswith("cuda"): torch.cuda.synchronize()
    df=pd.DataFrame(rows)
    metrics=compute_metrics(df.true_class,df.pred_class,df.true_regression,df.pred_regression)
    result={"status":"smoke_only" if args.limit else "legacy_validation_evaluated",
            "evaluation_object":"single_checkpoint_uncalibrated", "split":"valid", "n":len(df),
            "available_validation_n":full_count, "checkpoint":str(args.checkpoint),"data":str(args.data),
            "elapsed_seconds":time.perf_counter()-started,"metrics":metrics,
            "seed":args.seed,"checkpoint_epoch":checkpoint_epoch,"parameter_count":parameter_count,
            "peak_gpu_memory_bytes":torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None,
            "expected_historical_metrics":historical_metrics,
            "note":"Compare only after confirming checkpoint identity and complete dataset. This is not the calibrated ensemble."}
    args.output.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.output/"predictions.csv",index=False)
    if not args.limit:
        comparison={key:{"actual":value,"historical":historical_metrics[key],
                         "absolute_delta":abs(value-historical_metrics[key]),
                         "passed":bool(abs(value-historical_metrics[key])<=1e-5)}
                    for key,value in metrics.items() if key in historical_metrics}
        result["historical_comparison"]=comparison
        result["historical_reproduction_passed"]=len(comparison)==len(metrics) and all(v["passed"] for v in comparison.values())
    (args.output/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not args.limit and not result["historical_reproduction_passed"]:
        raise SystemExit("Historical metric comparison failed; inspect metrics.json before expanding experiments")


if __name__ == "__main__":
    main()
