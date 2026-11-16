# 20261116_063057_190925_publication_v1_mosei_B0_seed1113

- experiment_id: 20261116_063057_190925_publication_v1_mosei_B0_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 4011.116800658405
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6429716729021914
- macro_f1: 0.4759511017989431
- weighted_f1: 0.5610412412715031
- mae: 0.5164298047304138
- pearson: 0.7424436408609723
- acc2_including_zero: 0.772314270443613
- weighted_f1_binary_including_zero: 0.7831643775759433
- acc2_excluding_zero: 0.8365785813630042
- weighted_f1_binary_excluding_zero: 0.8381462504451275
- acc7: 0.5547835382148584
- n: 1871

开始：2026-11-16T06:30:57.191090+08:00

结束：2026-11-16T07:37:48.308114+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model B0 --seed 1113 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_063057_190925_publication_v1_mosei_B0_seed1113
```
