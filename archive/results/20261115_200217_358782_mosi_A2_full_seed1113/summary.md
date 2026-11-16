# 20261115_200217_358782_mosi_A2_full_seed1113

- experiment_id: 20261115_200217_358782_mosi_A2_full_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: retrained_ablation_validation_selected
- elapsed_seconds: 399.64864809811115
- exit_code: 0
- code_sha256: ec4df24e1a9446a143007639bb9d71e4e933c1348d16b55b9e45690466fafca1
- accuracy: 0.7903930131004366
- macro_f1: 0.6628219544846051
- weighted_f1: 0.8057184546044439
- mae: 0.8190191415459829
- pearson: 0.770975268460564
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8460430247380698
- acc2_excluding_zero: 0.8703703703703703
- weighted_f1_binary_excluding_zero: 0.8684960667897355
- acc7: 0.3799126637554585
- n: 229

开始：2026-11-15T20:02:17.358872+08:00

结束：2026-11-15T20:08:57.007633+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_mosi.py --ablation A2 --seed 1113 --checkpoint-format compact --output /root/expp/result/20261115_200217_358782_mosi_A2_full_seed1113
```
