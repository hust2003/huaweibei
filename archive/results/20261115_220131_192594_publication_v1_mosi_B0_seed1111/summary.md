# 20261115_220131_192594_publication_v1_mosi_B0_seed1111

- experiment_id: 20261115_220131_192594_publication_v1_mosi_B0_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 923.4236705377698
- exit_code: 0
- code_sha256: 52c7844f83600fbf3275c129681a6ab0d4f3b3b7665e0617ba9e352f90474dea
- accuracy: 0.7947598253275109
- macro_f1: 0.5425669895410768
- weighted_f1: 0.7713686932208667
- mae: 0.7166329477974681
- pearson: 0.7980445292383929
- acc2_including_zero: 0.8253275109170306
- weighted_f1_binary_including_zero: 0.8258918585964949
- acc2_excluding_zero: 0.8425925925925926
- weighted_f1_binary_excluding_zero: 0.8423573463573464
- acc7: 0.4497816593886463
- n: 229

开始：2026-11-15T22:01:31.192821+08:00

结束：2026-11-15T22:16:54.616755+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B0 --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_220131_192594_publication_v1_mosi_B0_seed1111
```
