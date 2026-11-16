# 20261116_015519_694605_publication_v1_mosei_P0_seed1111

- experiment_id: 20261116_015519_694605_publication_v1_mosei_P0_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3394.0627336464822
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6472474612506681
- macro_f1: 0.48067242901586216
- weighted_f1: 0.5657020440787492
- mae: 0.5117057060503278
- pearson: 0.7571641184281286
- acc2_including_zero: 0.7712453233564939
- weighted_f1_binary_including_zero: 0.7830625276223366
- acc2_excluding_zero: 0.8421418636995828
- weighted_f1_binary_excluding_zero: 0.8444864039889137
- acc7: 0.5483698556921432
- n: 1871

开始：2026-11-16T01:55:19.694743+08:00

结束：2026-11-16T02:51:53.757672+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model P0 --seed 1111 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_015519_694605_publication_v1_mosei_P0_seed1111
```
