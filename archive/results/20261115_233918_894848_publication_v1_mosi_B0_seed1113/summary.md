# 20261115_233918_894848_publication_v1_mosi_B0_seed1113

- experiment_id: 20261115_233918_894848_publication_v1_mosi_B0_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 673.6141914315522
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8165938864628821
- macro_f1: 0.5577571379428964
- weighted_f1: 0.7927895773340363
- mae: 0.7218286871064178
- pearson: 0.787273251367204
- acc2_including_zero: 0.8427947598253275
- weighted_f1_binary_including_zero: 0.8435171876768766
- acc2_excluding_zero: 0.8657407407407407
- weighted_f1_binary_excluding_zero: 0.8656435090696727
- acc7: 0.4672489082969432
- n: 229

开始：2026-11-15T23:39:18.895005+08:00

结束：2026-11-15T23:50:32.509396+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B0 --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_233918_894848_publication_v1_mosi_B0_seed1113
```
