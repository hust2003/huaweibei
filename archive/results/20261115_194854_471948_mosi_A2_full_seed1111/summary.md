# 20261115_194854_471948_mosi_A2_full_seed1111

- experiment_id: 20261115_194854_471948_mosi_A2_full_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: retrained_ablation_validation_selected
- elapsed_seconds: 365.68534034863114
- exit_code: 0
- code_sha256: 25bb15de512324ab271d5bc2eb5900fdd6a674643f1e5f72de5b9ceb6bfb6144
- accuracy: 0.8122270742358079
- macro_f1: 0.6697456153677352
- weighted_f1: 0.817977900794394
- mae: 0.7750006132478537
- pearson: 0.7674495911337254
- acc2_including_zero: 0.851528384279476
- weighted_f1_binary_including_zero: 0.8523888870648235
- acc2_excluding_zero: 0.8842592592592593
- weighted_f1_binary_excluding_zero: 0.8841754388531661
- acc7: 0.4104803493449782
- n: 229

开始：2026-11-15T19:48:54.472073+08:00

结束：2026-11-15T19:55:00.157609+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_mosi.py --ablation A2 --seed 1111 --checkpoint-format compact --output /root/expp/result/20261115_194854_471948_mosi_A2_full_seed1111
```
