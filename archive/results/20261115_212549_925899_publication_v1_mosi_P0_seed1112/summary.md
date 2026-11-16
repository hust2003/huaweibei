# 20261115_212549_925899_publication_v1_mosi_P0_seed1112

- experiment_id: 20261115_212549_925899_publication_v1_mosi_P0_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1247.2243793904781
- exit_code: 0
- code_sha256: 9af76228297aa61bae20216f9262e4c0b25d235250bc3062b221ab9212981403
- accuracy: 0.8165938864628821
- macro_f1: 0.5583405477456679
- weighted_f1: 0.7928670659691625
- mae: 0.7289584714463835
- pearson: 0.7886202511216933
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8479587762376294
- acc2_excluding_zero: 0.8657407407407407
- weighted_f1_binary_excluding_zero: 0.8658318237265605
- acc7: 0.42358078602620086
- n: 229

开始：2026-11-15T21:25:49.926138+08:00

结束：2026-11-15T21:46:37.150779+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model P0 --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_212549_925899_publication_v1_mosi_P0_seed1112
```
