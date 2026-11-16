# 20261115_222608_041277_publication_v1_mosi_TFR_seed1113

- experiment_id: 20261115_222608_041277_publication_v1_mosi_TFR_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 2161.134325310588
- exit_code: 0
- code_sha256: 8e9c450f602701d0bd847733d44b1ae054d42b95851e7523f775e7d169f25975
- accuracy: 0.8078602620087336
- macro_f1: 0.5527777777777777
- weighted_f1: 0.7861717612809316
- mae: 0.8007929032611535
- pearson: 0.7836700616153537
- acc2_including_zero: 0.8209606986899564
- weighted_f1_binary_including_zero: 0.8227005195298341
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8571988411650858
- acc7: 0.37554585152838427
- n: 229

开始：2026-11-15T22:26:08.041473+08:00

结束：2026-11-15T23:02:09.176010+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model TFR --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_222608_041277_publication_v1_mosi_TFR_seed1113
```
