# 20261115_213800_075217_publication_v1_mosi_EMT_three_seed_stage

- experiment_id: 20261115_213800_075217_publication_v1_mosi_EMT_three_seed_stage
- status: succeeded
- seed: None
- mask_seed: 20261115
- split: valid
- evaluation_object: official_architecture_controlled_protocol_baseline_stage
- elapsed_seconds: 4870.8382911123335
- exit_code: 0
- code_sha256: 826e726d2d40b3ec0d93b1ae3d40718472b7bf63e6c3efc48c4fe084fac70a6e

开始：2026-11-15T21:38:00.075380+08:00

结束：2026-11-15T22:59:10.913912+08:00

```bash
.venv/bin/python -u scripts/run_publication_stage.py --models EMT --parallel 1 --dataset mosi --trainer scripts/train_external_baseline.py --extra-data data/external/baselines/EMT_DLFR/provenance.json --wait-for-stage result/20261115_205604_398774_publication_v1_mosi_foundation_three_seed_stage --output /root/expp/result/20261115_213800_075217_publication_v1_mosi_EMT_three_seed_stage
```
