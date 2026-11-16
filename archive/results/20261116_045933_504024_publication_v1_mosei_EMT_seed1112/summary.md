# 20261116_045933_504024_publication_v1_mosei_EMT_seed1112

- experiment_id: 20261116_045933_504024_publication_v1_mosei_EMT_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3313.2047267854214
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6574024585783004
- macro_f1: 0.48631490757621343
- weighted_f1: 0.571134888636808
- mae: 0.5154865352125297
- pearson: 0.745541216137255
- acc2_including_zero: 0.8049171566007483
- weighted_f1_binary_including_zero: 0.8115332446468964
- acc2_excluding_zero: 0.8553546592489569
- weighted_f1_binary_excluding_zero: 0.8548083613713874
- acc7: 0.5467664350614645
- n: 1871

开始：2026-11-16T04:59:33.504175+08:00

结束：2026-11-16T05:54:46.709111+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMT --seed 1112 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_045933_504024_publication_v1_mosei_EMT_seed1112
```
