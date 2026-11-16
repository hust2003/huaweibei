# 20261115_194854_470352_mosi_A3_full_seed1111

- experiment_id: 20261115_194854_470352_mosi_A3_full_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: retrained_ablation_validation_selected
- elapsed_seconds: 419.0128203444183
- exit_code: 0
- code_sha256: 25bb15de512324ab271d5bc2eb5900fdd6a674643f1e5f72de5b9ceb6bfb6144
- accuracy: 0.7816593886462883
- macro_f1: 0.6103892692007445
- weighted_f1: 0.7901031739039112
- mae: 0.7606280127044067
- pearson: 0.7791195159812258
- acc2_including_zero: 0.8384279475982532
- weighted_f1_binary_including_zero: 0.8390635450585776
- acc2_excluding_zero: 0.8657407407407407
- weighted_f1_binary_excluding_zero: 0.8654304411166465
- acc7: 0.40611353711790393
- n: 229

开始：2026-11-15T19:48:54.470485+08:00

结束：2026-11-15T19:55:53.483497+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_mosi.py --ablation A3 --seed 1111 --checkpoint-format compact --output /root/expp/result/20261115_194854_470352_mosi_A3_full_seed1111
```
