# 20261115_233118_650333_publication_v1_mosi_BZ_seed1112

- experiment_id: 20261115_233118_650333_publication_v1_mosi_BZ_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 476.0125881358981
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8165938864628821
- macro_f1: 0.5574497574497576
- weighted_f1: 0.7922504970539905
- mae: 0.7250548371451391
- pearson: 0.7977478046788613
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8472947250239827
- acc2_excluding_zero: 0.8657407407407407
- weighted_f1_binary_excluding_zero: 0.8651922839438021
- acc7: 0.40611353711790393
- n: 229

开始：2026-11-15T23:31:18.650493+08:00

结束：2026-11-15T23:39:14.663300+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model BZ --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_233118_650333_publication_v1_mosi_BZ_seed1112
```
