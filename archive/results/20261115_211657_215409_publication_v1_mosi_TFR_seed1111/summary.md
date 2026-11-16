# 20261115_211657_215409_publication_v1_mosi_TFR_seed1111

- experiment_id: 20261115_211657_215409_publication_v1_mosi_TFR_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1807.6759588047862
- exit_code: 0
- code_sha256: 54b56cc0cc5713b43d2104c33355f0f87e3b70ddfbe107a9effa53787e132d32
- accuracy: 0.8034934497816594
- macro_f1: 0.5480523428539844
- weighted_f1: 0.7796911280922536
- mae: 0.7292439361350961
- pearson: 0.8028197814273634
- acc2_including_zero: 0.8296943231441049
- weighted_f1_binary_including_zero: 0.8301177601132198
- acc2_excluding_zero: 0.8518518518518519
- weighted_f1_binary_excluding_zero: 0.8513815402704291
- acc7: 0.4279475982532751
- n: 229

开始：2026-11-15T21:16:57.215642+08:00

结束：2026-11-15T21:47:04.891899+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model TFR --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_211657_215409_publication_v1_mosi_TFR_seed1111
```
