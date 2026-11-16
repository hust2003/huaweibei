# 20261115_213453_183531_publication_v1_mosi_TEXT_seed1113

- experiment_id: 20261115_213453_183531_publication_v1_mosi_TEXT_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 704.2745968066156
- exit_code: 0
- code_sha256: 3a8f448f10ba89a2ec4e40d3f52517ba04c4008d5f05ae1e87302a4c5c0653d7
- accuracy: 0.8078602620087336
- macro_f1: 0.5519574874413583
- weighted_f1: 0.7839377018134589
- mae: 0.7306140408115095
- pearson: 0.7880029447128013
- acc2_including_zero: 0.8427947598253275
- weighted_f1_binary_including_zero: 0.8430619888468136
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8561497818833119
- acc7: 0.38427947598253276
- n: 229

开始：2026-11-15T21:34:53.183761+08:00

结束：2026-11-15T21:46:37.458715+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model TEXT --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_213453_183531_publication_v1_mosi_TEXT_seed1113
```
