# 20261115_221658_562658_publication_v1_mosi_B2_seed1111

- experiment_id: 20261115_221658_562658_publication_v1_mosi_B2_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1013.5866225399077
- exit_code: 0
- code_sha256: 61fd2adb99fa0778533f9933ce9dc3b5850999a88e09fc29aa87f408f4ec2a04
- accuracy: 0.7903930131004366
- macro_f1: 0.539319321809062
- weighted_f1: 0.7669992597979025
- mae: 0.7276643112334362
- pearson: 0.787204690060086
- acc2_including_zero: 0.8209606986899564
- weighted_f1_binary_including_zero: 0.8214058503754362
- acc2_excluding_zero: 0.8379629629629629
- weighted_f1_binary_excluding_zero: 0.8375884634166424
- acc7: 0.44541484716157204
- n: 229

开始：2026-11-15T22:16:58.562860+08:00

结束：2026-11-15T22:33:52.149705+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B2 --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_221658_562658_publication_v1_mosi_B2_seed1111
```
