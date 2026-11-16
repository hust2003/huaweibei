# 20261116_005850_474318_publication_v1_mosi_MULT_seed1112

- experiment_id: 20261116_005850_474318_publication_v1_mosi_MULT_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1474.8008770123124
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db
- accuracy: 0.8122270742358079
- macro_f1: 0.5548501463495074
- weighted_f1: 0.7886602939807769
- mae: 0.693956502351308
- pearson: 0.8014231643242915
- acc2_including_zero: 0.8384279475982532
- weighted_f1_binary_including_zero: 0.8392707063083511
- acc2_excluding_zero: 0.8611111111111112
- weighted_f1_binary_excluding_zero: 0.8611111111111112
- acc7: 0.4759825327510917
- n: 229

开始：2026-11-16T00:58:50.474451+08:00

结束：2026-11-16T01:23:25.275548+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model MULT --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_005850_474318_publication_v1_mosi_MULT_seed1112
```
