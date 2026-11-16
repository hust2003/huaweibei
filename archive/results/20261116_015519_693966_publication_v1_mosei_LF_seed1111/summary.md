# 20261116_015519_693966_publication_v1_mosei_LF_seed1111

- experiment_id: 20261116_015519_693966_publication_v1_mosei_LF_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 2999.1141444332898
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6520577231427044
- macro_f1: 0.4839034700866926
- weighted_f1: 0.567121989098289
- mae: 0.5133054897797412
- pearson: 0.7583591169771975
- acc2_including_zero: 0.8006413682522715
- weighted_f1_binary_including_zero: 0.8084496627490717
- acc2_excluding_zero: 0.8484005563282336
- weighted_f1_binary_excluding_zero: 0.8489861027809814
- acc7: 0.5489043292357029
- n: 1871

开始：2026-11-16T01:55:19.694121+08:00

结束：2026-11-16T02:45:18.808487+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model LF --seed 1111 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_015519_693966_publication_v1_mosei_LF_seed1111
```
