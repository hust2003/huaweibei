# 20261116_005847_498705_publication_v1_mosi_MulT_three_seed_stage

- experiment_id: 20261116_005847_498705_publication_v1_mosi_MulT_three_seed_stage
- status: succeeded
- seed: None
- mask_seed: None
- split: valid
- evaluation_object: publication_training_controller
- elapsed_seconds: 2661.9093110114336
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db

开始：2026-11-16T00:58:47.498858+08:00

结束：2026-11-16T01:43:09.408671+08:00

```bash
.venv/bin/python -u scripts/run_publication_stage.py --models MULT --seeds 1111 1112 1113 --parallel 2 --trainer scripts/train_external_baseline.py --extra-data data/external/baselines/MulT/provenance.json --output /root/expp/result/20261116_005847_498705_publication_v1_mosi_MulT_three_seed_stage
```
