# 20261115_212717_525655_publication_v1_mosi_foundation_TFR_shared_evaluation_stage

- experiment_id: 20261115_212717_525655_publication_v1_mosi_foundation_TFR_shared_evaluation_stage
- status: failed
- seed: None
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_matched_mask_evaluation_stage
- elapsed_seconds: 1482.704243980348
- exit_code: 1
- code_sha256: a449d6642231fdaf4d9a6f2fbba15b55c9181bae354e4e0ccd086d738fd8d223

开始：2026-11-15T21:27:17.525829+08:00

结束：2026-11-15T21:52:00.230302+08:00

```bash
.venv/bin/python -u scripts/run_publication_evaluations.py --training-stage result/20261115_205604_398774_publication_v1_mosi_foundation_three_seed_stage --training-stage result/20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_212717_525655_publication_v1_mosi_foundation_TFR_shared_evaluation_stage
```
