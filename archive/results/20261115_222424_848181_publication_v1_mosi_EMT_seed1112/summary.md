# 20261115_222424_848181_publication_v1_mosi_EMT_seed1112

- experiment_id: 20261115_222424_848181_publication_v1_mosi_EMT_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1184.0923024602234
- exit_code: 0
- code_sha256: 61fd2adb99fa0778533f9933ce9dc3b5850999a88e09fc29aa87f408f4ec2a04
- accuracy: 0.8034934497816594
- macro_f1: 0.5487071225542953
- weighted_f1: 0.7798564833911827
- mae: 0.7053170368099773
- pearson: 0.801568129487749
- acc2_including_zero: 0.834061135371179
- weighted_f1_binary_including_zero: 0.8345972656666701
- acc2_excluding_zero: 0.8518518518518519
- weighted_f1_binary_excluding_zero: 0.8516304436304436
- acc7: 0.4104803493449782
- n: 229

开始：2026-11-15T22:24:24.848494+08:00

结束：2026-11-15T22:44:08.941191+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMT --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_222424_848181_publication_v1_mosi_EMT_seed1112
```
