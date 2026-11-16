# 20261116_055450_082544_publication_v1_mosei_P0_seed1113

- experiment_id: 20261116_055450_082544_publication_v1_mosei_P0_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3861.521972320974
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6413682522715125
- macro_f1: 0.47502272337396656
- weighted_f1: 0.5607862259407518
- mae: 0.519109945888193
- pearson: 0.7435450714830164
- acc2_including_zero: 0.7621592731159808
- weighted_f1_binary_including_zero: 0.774285858014914
- acc2_excluding_zero: 0.8344923504867872
- weighted_f1_binary_excluding_zero: 0.8366171424230779
- acc7: 0.5558524853019775
- n: 1871

开始：2026-11-16T05:54:50.082714+08:00

结束：2026-11-16T06:59:11.604907+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model P0 --seed 1113 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_055450_082544_publication_v1_mosei_P0_seed1113
```
