# 20261116_053149_464240_publication_v1_mosei_LF_seed1113

- experiment_id: 20261116_053149_464240_publication_v1_mosei_LF_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3545.1081953421235
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6376269374665954
- macro_f1: 0.4734077473607084
- weighted_f1: 0.5568483967034127
- mae: 0.5272406452255277
- pearson: 0.7467835621031829
- acc2_including_zero: 0.7680384820951363
- weighted_f1_binary_including_zero: 0.7797354114967352
- acc2_excluding_zero: 0.8296244784422809
- weighted_f1_binary_excluding_zero: 0.832067570360992
- acc7: 0.5451630144307856
- n: 1871

开始：2026-11-16T05:31:49.464397+08:00

结束：2026-11-16T06:30:54.572789+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model LF --seed 1113 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_053149_464240_publication_v1_mosei_LF_seed1113
```
