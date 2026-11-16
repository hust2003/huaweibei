# 20261115_212013_721666_publication_v1_mosi_LF_seed1112

- experiment_id: 20261115_212013_721666_publication_v1_mosi_LF_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 876.1047819778323
- exit_code: 0
- code_sha256: 54b56cc0cc5713b43d2104c33355f0f87e3b70ddfbe107a9effa53787e132d32
- accuracy: 0.8209606986899564
- macro_f1: 0.5600138600138601
- weighted_f1: 0.7964157641013536
- mae: 0.7199287086432418
- pearson: 0.7983606236591656
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8472947250239827
- acc2_excluding_zero: 0.8703703703703703
- weighted_f1_binary_excluding_zero: 0.8697166599493416
- acc7: 0.42358078602620086
- n: 229

开始：2026-11-15T21:20:13.721878+08:00

结束：2026-11-15T21:34:49.826934+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model LF --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_212013_721666_publication_v1_mosi_LF_seed1112
```
