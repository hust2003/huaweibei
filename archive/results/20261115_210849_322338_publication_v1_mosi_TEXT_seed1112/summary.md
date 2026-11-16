# 20261115_210849_322338_publication_v1_mosi_TEXT_seed1112

- experiment_id: 20261115_210849_322338_publication_v1_mosi_TEXT_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 680.2068379558623
- exit_code: 0
- code_sha256: c8f04d21e193e311232687b582693f64e186bc9d0f04680233362eb960b9ff74
- accuracy: 0.8078602620087336
- macro_f1: 0.5512820512820512
- weighted_f1: 0.7837420221699698
- mae: 0.7343820278740215
- pearson: 0.7910867251525657
- acc2_including_zero: 0.8384279475982532
- weighted_f1_binary_including_zero: 0.8385687093110674
- acc2_excluding_zero: 0.8564814814814815
- weighted_f1_binary_excluding_zero: 0.8558952000778575
- acc7: 0.42358078602620086
- n: 229

开始：2026-11-15T21:08:49.322643+08:00

结束：2026-11-15T21:20:09.529762+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model TEXT --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_210849_322338_publication_v1_mosi_TEXT_seed1112
```
