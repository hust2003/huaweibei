# 20261115_224959_528002_publication_v1_mosi_BZ_seed1111

- experiment_id: 20261115_224959_528002_publication_v1_mosi_BZ_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 599.541089579463
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.7860262008733624
- macro_f1: 0.5365049264129942
- weighted_f1: 0.7632490004685992
- mae: 0.7218250353621344
- pearson: 0.7815074905969919
- acc2_including_zero: 0.8122270742358079
- weighted_f1_binary_including_zero: 0.8132064965205162
- acc2_excluding_zero: 0.8333333333333334
- weighted_f1_binary_excluding_zero: 0.8333333333333334
- acc7: 0.45414847161572053
- n: 229

开始：2026-11-15T22:49:59.528159+08:00

结束：2026-11-15T22:59:59.069449+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model BZ --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_224959_528002_publication_v1_mosi_BZ_seed1111
```
