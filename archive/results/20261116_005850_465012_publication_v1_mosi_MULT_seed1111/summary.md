# 20261116_005850_465012_publication_v1_mosi_MULT_seed1111

- experiment_id: 20261116_005850_465012_publication_v1_mosi_MULT_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1506.6915550343692
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db
- accuracy: 0.8078602620087336
- macro_f1: 0.5509472606246799
- weighted_f1: 0.7837991937160833
- mae: 0.7207701277093531
- pearson: 0.7953526554227281
- acc2_including_zero: 0.834061135371179
- weighted_f1_binary_including_zero: 0.8343432104494143
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8558952000778575
- acc7: 0.462882096069869
- n: 229

开始：2026-11-16T00:58:50.465163+08:00

结束：2026-11-16T01:23:57.156917+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model MULT --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_005850_465012_publication_v1_mosi_MULT_seed1111
```
