# 20261115_214710_013761_publication_v1_mosi_TFR_seed1112

- experiment_id: 20261115_214710_013761_publication_v1_mosi_TFR_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 2334.913565400988
- exit_code: 0
- code_sha256: eac45bcfff45737bf8ea3a8d060077eeda11687f4abd346d18540c25dedf3bea
- accuracy: 0.8078602620087336
- macro_f1: 0.5522897221767371
- weighted_f1: 0.785095205373174
- mae: 0.7426573099104858
- pearson: 0.7954236781854528
- acc2_including_zero: 0.8296943231441049
- weighted_f1_binary_including_zero: 0.8310722168674268
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8569033466152808
- acc7: 0.4410480349344978
- n: 229

开始：2026-11-15T21:47:10.013911+08:00

结束：2026-11-15T22:26:04.927698+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model TFR --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_214710_013761_publication_v1_mosi_TFR_seed1112
```
