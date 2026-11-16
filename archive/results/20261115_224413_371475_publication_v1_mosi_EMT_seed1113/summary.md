# 20261115_224413_371475_publication_v1_mosi_EMT_seed1113

- experiment_id: 20261115_224413_371475_publication_v1_mosi_EMT_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 893.7326804511249
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8078602620087336
- macro_f1: 0.5522377842581564
- weighted_f1: 0.784718327428592
- mae: 0.7043802829939205
- pearson: 0.8050251074898711
- acc2_including_zero: 0.834061135371179
- weighted_f1_binary_including_zero: 0.8351951287056857
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.856754014737208
- acc7: 0.42358078602620086
- n: 229

开始：2026-11-15T22:44:13.371679+08:00

结束：2026-11-15T22:59:07.104594+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMT --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_224413_371475_publication_v1_mosi_EMT_seed1113
```
