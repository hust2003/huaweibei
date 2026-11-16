# 20261116_015516_772463_publication_v1_mosei_core_four_methods_three_seed_stage

- experiment_id: 20261116_015516_772463_publication_v1_mosei_core_four_methods_three_seed_stage
- status: succeeded
- seed: None
- mask_seed: None
- split: valid
- evaluation_object: publication_training_controller
- elapsed_seconds: 23738.420415967703
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720

开始：2026-11-16T01:55:16.772622+08:00

结束：2026-11-16T08:30:55.193260+08:00

```bash
.venv/bin/python -u scripts/run_publication_stage.py --dataset mosei --models LF P0 B0 EMT --seeds 1111 1112 1113 --parallel 2 --trainer scripts/train_external_baseline.py --extra-data data/external/baselines/EMT_DLFR/provenance.json --output /root/expp/result/20261116_015516_772463_publication_v1_mosei_core_four_methods_three_seed_stage
```
