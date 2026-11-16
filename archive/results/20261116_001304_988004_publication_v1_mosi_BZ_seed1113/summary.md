# 20261116_001304_988004_publication_v1_mosi_BZ_seed1113

- experiment_id: 20261116_001304_988004_publication_v1_mosi_BZ_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 505.49929973483086
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8209606986899564
- macro_f1: 0.5600356550926894
- weighted_f1: 0.7961191514083075
- mae: 0.7140757391985717
- pearson: 0.7948066356569103
- acc2_including_zero: 0.851528384279476
- weighted_f1_binary_including_zero: 0.8512505468077901
- acc2_excluding_zero: 0.8703703703703703
- weighted_f1_binary_excluding_zero: 0.8694497053872055
- acc7: 0.43231441048034935
- n: 229

开始：2026-11-16T00:13:04.988163+08:00

结束：2026-11-16T00:21:30.487685+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model BZ --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_001304_988004_publication_v1_mosi_BZ_seed1113
```
