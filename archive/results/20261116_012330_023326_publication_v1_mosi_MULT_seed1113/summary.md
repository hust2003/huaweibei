# 20261116_012330_023326_publication_v1_mosi_MULT_seed1113

- experiment_id: 20261116_012330_023326_publication_v1_mosi_MULT_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1174.8336019031703
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db
- accuracy: 0.8165938864628821
- macro_f1: 0.5580854700854702
- weighted_f1: 0.7933606539021387
- mae: 0.6945090902944839
- pearson: 0.7988986277145153
- acc2_including_zero: 0.8384279475982532
- weighted_f1_binary_including_zero: 0.8396062248254788
- acc2_excluding_zero: 0.8657407407407407
- weighted_f1_binary_excluding_zero: 0.8659956912057752
- acc7: 0.43231441048034935
- n: 229

开始：2026-11-16T01:23:30.023475+08:00

结束：2026-11-16T01:43:04.857278+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model MULT --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_012330_023326_publication_v1_mosi_MULT_seed1113
```
