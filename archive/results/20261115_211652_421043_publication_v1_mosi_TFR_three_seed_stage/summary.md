# 20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage

- experiment_id: 20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage
- status: succeeded
- seed: None
- mask_seed: 20261115
- split: valid
- evaluation_object: official_architecture_controlled_protocol_baseline_stage
- elapsed_seconds: 6319.487358771265
- exit_code: 0
- code_sha256: 54b56cc0cc5713b43d2104c33355f0f87e3b70ddfbe107a9effa53787e132d32

开始：2026-11-15T21:16:52.421283+08:00

结束：2026-11-15T23:02:11.908924+08:00

```bash
.venv/bin/python -u scripts/run_publication_stage.py --models TFR --parallel 1 --dataset mosi --trainer scripts/train_external_baseline.py --extra-data data/external/baselines/TFRNet/provenance.json --output /root/expp/result/20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage
```
