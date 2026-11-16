# 20261115_223035_266476_publication_v1_mosi_EMOE_three_seed_stage

- experiment_id: 20261115_223035_266476_publication_v1_mosi_EMOE_three_seed_stage
- status: succeeded
- seed: None
- mask_seed: None
- split: valid
- evaluation_object: publication_training_controller
- elapsed_seconds: 3621.512987483293
- exit_code: 0
- code_sha256: 12f7f996ee72e4c8f7ff065c4741b4874c89099a4689b55be0cf64b45108c5c4

开始：2026-11-15T22:30:35.266748+08:00

结束：2026-11-15T23:30:56.779998+08:00

```bash
.venv/bin/python -u scripts/run_publication_stage.py --models EMOE --seeds 1111 1112 1113 --parallel 1 --trainer scripts/train_external_baseline.py --extra-data data/external/baselines/EMOE/provenance.json --wait-for-stage result/20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage --output /root/expp/result/20261115_223035_266476_publication_v1_mosi_EMOE_three_seed_stage
```
