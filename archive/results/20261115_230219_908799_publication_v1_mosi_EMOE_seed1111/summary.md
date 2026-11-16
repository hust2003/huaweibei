# 20261115_230219_908799_publication_v1_mosi_EMOE_seed1111

- experiment_id: 20261115_230219_908799_publication_v1_mosi_EMOE_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 375.82497898861766
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8078602620087336
- macro_f1: 0.5523215523215523
- weighted_f1: 0.7839199629592642
- mae: 0.7424034241700798
- pearson: 0.800318155826911
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8472947250239827
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8561497818833119
- acc7: 0.39737991266375544
- n: 229

开始：2026-11-15T23:02:19.908937+08:00

结束：2026-11-15T23:08:35.734127+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMOE --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_230219_908799_publication_v1_mosi_EMOE_seed1111
```
