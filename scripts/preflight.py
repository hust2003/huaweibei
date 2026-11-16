"""CPU data checks; no torch import or model download. Local trusted pickles only."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT/"data"/"competition_aligned_50.pkl")
    parser.add_argument("--require-competition-full", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="Explicit path inside a new result/ run directory")
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Missing input: {args.data}")
    with args.data.open("rb") as handle:
        dataset = pickle.load(handle)
    counts, id_sets, videos, records = {}, {}, {}, {}
    for split in ("train", "valid", "test"):
        data = dataset[split]
        n = len(data["audio"])
        counts[split] = n
        for key, shape in (("text_bert", (n,3,50)), ("audio", (n,50,74)), ("vision", (n,50,35))):
            if np.shape(data[key]) != shape:
                raise SystemExit(f"{split}.{key}: expected {shape}, got {np.shape(data[key])}")
            if not np.isfinite(data[key]).all():
                raise SystemExit(f"Non-finite values in {split}.{key}")
        cls = np.asarray(data["classification_labels"]).reshape(-1)
        reg = np.asarray(data["regression_labels"]).reshape(-1)
        expected = np.where(reg < 0, 0, np.where(reg > 0, 2, 1))
        if len(cls) != n or len(reg) != n or not np.isfinite(reg).all() or not np.array_equal(cls,expected):
            raise SystemExit(f"Invalid labels in {split}")
        ids = [str(i) for i in data["id"]]
        if len(ids) != n or len(set(ids)) != n:
            raise SystemExit(f"Invalid/duplicate IDs in {split}")
        id_sets[split] = set(ids)
        videos[split] = {s.split("$_$")[0] for s in ids}
        tb = np.asarray(data["text_bert"])
        attention = tb[:,1] > 0
        content = attention & ~np.isin(tb[:,0], [0,101,102])
        records[split] = {"class_counts":np.bincount(cls.astype(int),minlength=3).tolist(),
                          "mean_content_length":float(content.sum(1).mean()),
                          "legacy_special_positions":int((attention & ~content).sum())}
    overlap = {}
    for a,b in (("train","valid"),("train","test"),("valid","test")):
        shared = id_sets[a] & id_sets[b]
        if shared:
            raise SystemExit(f"Exact sample ID overlap between {a} and {b}: {len(shared)}")
        overlap[f"{a}_{b}_shared_source_videos"] = len(videos[a] & videos[b])
    full = counts == {"train":3395,"valid":728,"test":727}
    if args.require_competition_full and not full:
        raise SystemExit(f"Not the report's complete competition data: {counts}")
    versions = {}
    for package in ("torch","transformers","numpy","pandas","scipy","scikit-learn"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    result = {"status":"data_preflight_passed", "data":str(args.data.resolve()),
              "dataset":"competition_full" if full else "competition_sample_or_custom",
              "counts":counts,"splits":records,"overlap":overlap,"versions":versions,
              "model_runtime_tested":False,"public_benchmark_data":False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
