# 20261116_035855_752377_publication_v1_mosei_P0_seed1112

- experiment_id: 20261116_035855_752377_publication_v1_mosei_P0_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3633.1990479268134
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6461785141635489
- macro_f1: 0.479772495035379
- weighted_f1: 0.5641043240174061
- mae: 0.5120530344980392
- pearson: 0.7600965670908153
- acc2_including_zero: 0.7760555852485302
- weighted_f1_binary_including_zero: 0.7872155522238876
- acc2_excluding_zero: 0.8407510431154381
- weighted_f1_binary_excluding_zero: 0.8428628239190765
- acc7: 0.5537145911277391
- n: 1871

开始：2026-11-16T03:58:55.752539+08:00

结束：2026-11-16T04:59:28.951803+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model P0 --seed 1112 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_035855_752377_publication_v1_mosei_P0_seed1112
```
