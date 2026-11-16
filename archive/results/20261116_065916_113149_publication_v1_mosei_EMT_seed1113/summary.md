# 20261116_065916_113149_publication_v1_mosei_EMT_seed1113

- experiment_id: 20261116_065916_113149_publication_v1_mosei_EMT_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 5496.309511214495
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6472474612506681
- macro_f1: 0.48001266675086457
- weighted_f1: 0.5629749913498228
- mae: 0.5132007857469543
- pearson: 0.7537487822076078
- acc2_including_zero: 0.7958311063602351
- weighted_f1_binary_including_zero: 0.803858671838851
- acc2_excluding_zero: 0.8421418636995828
- weighted_f1_binary_excluding_zero: 0.84278360493432
- acc7: 0.5430251202565473
- n: 1871

开始：2026-11-16T06:59:16.113292+08:00

结束：2026-11-16T08:30:52.422989+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMT --seed 1113 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_065916_113149_publication_v1_mosei_EMT_seed1113
```
