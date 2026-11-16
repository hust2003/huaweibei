# 20261116_042908_607853_publication_v1_mosei_B0_seed1112

- experiment_id: 20261116_042908_607853_publication_v1_mosei_B0_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3757.400789361447
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.65793693212186
- macro_f1: 0.4904944400684423
- weighted_f1: 0.5717607821182692
- mae: 0.5144212334021082
- pearson: 0.75091555010054
- acc2_including_zero: 0.8193479422768573
- weighted_f1_binary_including_zero: 0.82563263762035
- acc2_excluding_zero: 0.8560500695410292
- weighted_f1_binary_excluding_zero: 0.8565174140943784
- acc7: 0.5440940673436665
- n: 1871

开始：2026-11-16T04:29:08.608003+08:00

结束：2026-11-16T05:31:46.008982+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model B0 --seed 1112 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_042908_607853_publication_v1_mosei_B0_seed1112
```
