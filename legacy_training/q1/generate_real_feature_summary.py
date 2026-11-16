#!/usr/bin/env python3
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def effective_length(array):
    values = np.asarray(array)
    if values.ndim < 2:
        return 0
    norms = np.linalg.norm(values, axis=-1)
    return int(np.count_nonzero(norms > 1e-6))


def main():
    root = Path(__file__).resolve().parents[1]
    result_dir = root / "result" / "result1"
    manifest = pd.read_csv(result_dir / "attachment1_manifest.csv")
    features = pickle.load((result_dir / "features_aligned_50.pkl").open("rb"))["test"]
    metadata = manifest.set_index("sample_id")
    rows = []
    wide_rows = []
    for index, sample_id in enumerate(features["id"]):
        sample_id = str(sample_id)
        meta = metadata.loc[sample_id]
        wide = {
            "sample_id": sample_id,
            "video_id": meta["video_id"],
            "clip_id": meta["clip_id"],
            "video_duration_sec": float(meta["duration_sec"]),
        }
        success = True
        for modality, key in (("text", "text"), ("audio", "audio"), ("vision", "vision")):
            array = np.asarray(features[key][index])
            raw_length = int(array.shape[0]) if array.ndim >= 2 else 0
            valid_length = effective_length(array)
            dimension = int(array.shape[-1]) if array.ndim >= 2 else 0
            padding = 1.0 - valid_length / raw_length if raw_length else 0.0
            success = success and valid_length > 0
            rows.append({
                "sample_id": sample_id,
                "video_id": meta["video_id"],
                "clip_id": meta["clip_id"],
                "annotation": meta["annotation"],
                "regression_label": float(meta["label"]),
                "video_duration_sec": float(meta["duration_sec"]),
                "modality": modality,
                "raw_sequence_length": raw_length,
                "effective_length": valid_length,
                "normalized_length": 50,
                "feature_dim": dimension,
                "alignment_granularity": "uniform_50_positions",
                "padding_rule": "zero_padding",
                "padding_count": raw_length - valid_length,
                "padding_rate": padding,
                "extraction_success": valid_length > 0,
            })
            wide[f"{modality}_effective_length"] = valid_length
            wide[f"{modality}_dim"] = dimension
            wide[f"{modality}_padding_rate"] = padding
        wide["all_modalities_success"] = success
        wide_rows.append(wide)
    pd.DataFrame(rows).to_csv(result_dir / "feature_summary_100.csv", index=False)
    pd.DataFrame(wide_rows).to_csv(result_dir / "feature_summary_wide_100.csv", index=False)
    audit_rows = []
    for i in range(100):
        sample_id = str(features["id"][i])
        text_len = effective_length(features["text"][i])
        audio_len = effective_length(features["audio"][i])
        vision_len = effective_length(features["vision"][i])
        
        if text_len > 0 and audio_len > 0 and vision_len > 0:
            status = "success"
            warning = "none"
        elif vision_len == 0:
            status = "partial"
            warning = "vision_missing"
        else:
            status = "partial"
            warning = "incomplete_modalities"
        
        audit_rows.append({
            "sample_id": sample_id,
            "text_positions": f"[0-{text_len}]",
            "audio_positions": f"[0-{audio_len}]",
            "vision_positions": f"[0-{vision_len}]",
            "alignment_method": "truncate_and_right_zero_pad_to_50",
            "has_timestamp_mapping": False,
            "extraction_status": status,
            "warning_message": warning,
        })
    
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(result_dir / "alignment_audit_100.csv", index=False)
    print(f"long_rows={len(rows)} wide_rows={len(wide_rows)} audit_rows={len(audit)}")
    print(f"all_modalities_success={sum(row['all_modalities_success'] for row in wide_rows)}")


if __name__ == "__main__":
    main()
