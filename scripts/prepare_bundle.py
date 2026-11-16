"""Stage the existing project without changing its source files. Run from any cwd."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import argparse
import pickle
import shutil
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

BUNDLE = Path(__file__).resolve().parents[1]
WORKSPACE = BUNDLE.parent
SOURCE = WORKSPACE / "代码"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            # Only clean up the interrupted staging copy of a legacy checkpoint.
            if source.suffix == ".pt" and destination.is_relative_to(BUNDLE/"legacy_inference"/"weights"):
                destination.unlink()
            else:
                raise FileExistsError(f"Refusing to overwrite a different file: {destination}")
        else:
            return
    print(f"Copying {destination.relative_to(BUNDLE)} ({source.stat().st_size/1e6:.1f} MB)", flush=True)
    shutil.copy2(source, destination)


class StorageType:
    """A symbolic dtype; never materialize tensor storage or import torch."""
    def __init__(self, name):
        self.name = name


def rebuild_tensor(storage, offset, size, stride, *args):
    return {"shape": list(size), "dtype": storage[1].name, "numel": math.prod(size)}


class MetadataReader(pickle.Unpickler):
    """Read only the metadata of these tensor-only competition checkpoints."""
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return StorageType(name)
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return rebuild_tensor
        raise pickle.UnpicklingError(f"Unsupported checkpoint global: {module}.{name}")

    def persistent_load(self, storage):
        if storage[0] != "storage":
            raise pickle.UnpicklingError("Unsupported persistent object")
        return storage


def checkpoint_metadata(path):
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        ck = MetadataReader(io.BytesIO(archive.read(member))).load()
    tensors = ck.pop("state_dict")
    return {**ck, "tensor_count": len(tensors),
            "state_dict_numel": sum(v["numel"] for v in tensors.values()),
            "tensors": tensors}


def dataset_audit(path):
    # This is the user's local competition pickle; do not use this loader on unknown files.
    with path.open("rb") as handle:
        dataset = pickle.load(handle)
    out = {"path": path.relative_to(BUNDLE).as_posix(), "splits": {}, "overlap": {}}
    id_sets, video_sets, text_sets = {}, {}, {}
    for split, data in dataset.items():
        ids = [str(x) for x in data["id"]]
        id_sets[split] = set(ids)
        video_sets[split] = {s.split("$_$")[0] for s in ids}
        texts = [str(x).strip().lower() for x in data["raw_text"]]
        text_sets[split] = {s for s in texts if s}
        tb = np.asarray(data["text_bert"])
        attention = tb[:, 1] > 0
        content = attention & ~np.isin(tb[:, 0], [0, 101, 102])
        cls = np.asarray(data["classification_labels"]).reshape(-1)
        reg = np.asarray(data["regression_labels"]).reshape(-1)
        record = {"n": len(ids), "shapes": {k: list(v.shape) for k,v in data.items() if hasattr(v,"shape")},
                  "class_counts": np.bincount(cls.astype(int), minlength=3).tolist(),
                  "label_mismatches": int((cls != np.where(reg < 0, 0, np.where(reg > 0, 2, 1))).sum()),
                  "duplicate_ids": len(ids)-len(set(ids)), "content_positions": int(content.sum()),
                  "special_positions_in_legacy_valid": int((attention & ~content).sum()),
                  "mean_content_length": float(content.sum(1).mean()),
                  "unk_content_positions": int(((tb[:,0] == 100) & content).sum()),
                  "nonfinite": {}, "zero_content_positions": {}, "all_zero_samples": {}}
        for modality in ("text", "audio", "vision"):
            values = np.asarray(data[modality])
            record["nonfinite"][modality] = int((~np.isfinite(values)).sum())
            nonzero = np.abs(values).sum(-1) > 1e-12
            record["zero_content_positions"][modality] = int((content & ~nonzero).sum())
            record["all_zero_samples"][modality] = int((~nonzero.any(1)).sum())
        out["splits"][split] = record
    for a,b in (("train","valid"),("train","test"),("valid","test")):
        out["overlap"][f"{a}_{b}"] = {
            "exact_ids": sorted(id_sets[a] & id_sets[b]),
            "source_videos": sorted(video_sets[a] & video_sets[b]),
            "normalized_text_count": len(text_sets[a] & text_sets[b])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-checkpoints", action="store_true", help="Also copy all historical ensemble checkpoints (12.47 GB total)")
    args = parser.parse_args()
    audit = BUNDLE / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    inventory = []
    for path in WORKSPACE.rglob("*"):
        if path.is_file() and BUNDLE not in path.parents:
            inventory.append({"path": path.relative_to(WORKSPACE).as_posix(), "bytes": path.stat().st_size})
    with (audit / "source_inventory.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes"])
        writer.writeheader(); writer.writerows(inventory)

    for folder in ("src", "q1", "q2", "q3", "configs"):
        for path in (SOURCE / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                copy_file(path, BUNDLE / "legacy_training" / path.relative_to(SOURCE))
    for name in ("requirements.txt", "requirements-q1.txt", "README.md"):
        copy_file(SOURCE/name, BUNDLE/"legacy_training"/name)
    full = SOURCE / "华为杯E题_完整版附件"
    for path in full.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            if path.suffix == ".pt" and not args.all_checkpoints and path != full/"weights"/"seed_1111"/"best_joint.pt":
                continue
            copy_file(path, BUNDLE/"legacy_inference"/path.relative_to(full))
    for path in SOURCE.rglob("*"):
        if path.is_file() and path.relative_to(SOURCE).parts[0].startswith("问题"):
            copy_file(path, BUNDLE/"legacy_artifacts"/path.relative_to(SOURCE))
    for path in [WORKSPACE/"E26104870011.pdf", WORKSPACE/"E26104870011.docx",
                 WORKSPACE/"Multimodal_MSA_Codex_Handoff.md", WORKSPACE/"s00530-026-02705-z.pdf",
                 WORKSPACE/"multimedia system"/"s00530-025-02025-8.pdf"]:
        copy_file(path, BUNDLE/"references"/path.name)
    archive_path = next(SOURCE.glob("E*.zip"))
    copy_file(archive_path, BUNDLE/"data"/"competition_source.zip")
    with zipfile.ZipFile(archive_path) as archive:
        save_json(audit/"archive_contents.json", [{"name":i.filename, "bytes":i.file_size} for i in archive.infolist()])
        extracted = []
        for member in archive.infolist():
            name = member.filename
            target = None
            if "/aligned_50_" in name and name.endswith(".pkl"):
                target = BUNDLE/"data"/"aligned_50_sample.pkl"
            elif "附件3-" in name and "/对齐版本/" in name and name.endswith(".pkl"):
                target = BUNDLE/"data"/"attachment3_aligned"/Path(name).name
            elif "附件4-" in name and "/对齐版本/" in name and name.endswith(".pkl"):
                target = BUNDLE/"data"/"attachment4_aligned"/Path(name).name
            if target:
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    with archive.open(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                if target.stat().st_size != member.file_size:
                    raise ValueError(f"Extracted size mismatch: {target}")
                extracted.append({"archive_member":name,"destination":target.relative_to(BUNDLE).as_posix()})
        save_json(audit/"extracted_data.json", extracted)
    save_json(audit/"data_audit.json", dataset_audit(BUNDLE/"data"/"aligned_50_sample.pkl"))
    full_data = Path(r"D:\2026华为杯\E题\E题数据\附件2-数据集特征文件\aligned_50.pkl")
    if full_data.exists():
        copy_file(full_data, BUNDLE/"data"/"competition_aligned_50.pkl")
        save_json(audit/"competition_data_audit.json", dataset_audit(BUNDLE/"data"/"competition_aligned_50.pkl"))
        copy_file(full_data.with_name("label.xlsx"), BUNDLE/"data"/"competition_label.xlsx")
    metadata = {}
    for path in sorted((full/"weights").rglob("*.pt")):
        destination = BUNDLE/"legacy_inference"/path.relative_to(full)
        metadata[destination.relative_to(BUNDLE).as_posix()] = {
            **checkpoint_metadata(path), "staged": destination.exists(),
            "original_source": str(path.resolve())}
    save_json(audit/"checkpoint_metadata.json", metadata)
    rows = [{"path":name, "epoch":m.get("epoch"), "tensor_count":m["tensor_count"],
             "state_dict_numel":m["state_dict_numel"], **m.get("metrics",{})} for name,m in metadata.items()]
    with (audit/"checkpoint_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"inspected_checkpoints":len(metadata), "staged_checkpoints":sum(m["staged"] for m in metadata.values()), "extracted_data_files":len(extracted),
                      "sample_counts":{k:v["n"] for k,v in dataset_audit(BUNDLE/"data"/"aligned_50_sample.pkl")["splits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
