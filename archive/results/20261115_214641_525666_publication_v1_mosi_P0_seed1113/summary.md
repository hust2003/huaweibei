# 20261115_214641_525666_publication_v1_mosi_P0_seed1113

- experiment_id: 20261115_214641_525666_publication_v1_mosi_P0_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 863.2489224374294
- exit_code: 0
- code_sha256: eac45bcfff45737bf8ea3a8d060077eeda11687f4abd346d18540c25dedf3bea
- accuracy: 0.8034934497816594
- macro_f1: 0.5472823593209027
- weighted_f1: 0.7790773353647307
- mae: 0.7109817879103677
- pearson: 0.8022429496888845
- acc2_including_zero: 0.8296943231441049
- weighted_f1_binary_including_zero: 0.8295386537723141
- acc2_excluding_zero: 0.8518518518518519
- weighted_f1_binary_excluding_zero: 0.8507996632996634
- acc7: 0.4366812227074236
- n: 229

开始：2026-11-15T21:46:41.525811+08:00

结束：2026-11-15T22:01:04.774899+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model P0 --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_214641_525666_publication_v1_mosi_P0_seed1113
```
