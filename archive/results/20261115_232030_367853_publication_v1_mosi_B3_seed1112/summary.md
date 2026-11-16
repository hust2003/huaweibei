# 20261115_232030_367853_publication_v1_mosi_B3_seed1112

- experiment_id: 20261115_232030_367853_publication_v1_mosi_B3_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 645.7548932209611
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8078602620087336
- macro_f1: 0.5516174052425762
- weighted_f1: 0.7839878845081982
- mae: 0.7263743072406563
- pearson: 0.7939414196886473
- acc2_including_zero: 0.8384279475982532
- weighted_f1_binary_including_zero: 0.8388296698510035
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8561497818833119
- acc7: 0.4585152838427948
- n: 229

开始：2026-11-15T23:20:30.368004+08:00

结束：2026-11-15T23:31:16.123086+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B3 --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_232030_367853_publication_v1_mosi_B3_seed1112
```
