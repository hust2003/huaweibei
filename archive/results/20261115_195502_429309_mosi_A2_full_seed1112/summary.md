# 20261115_195502_429309_mosi_A2_full_seed1112

- experiment_id: 20261115_195502_429309_mosi_A2_full_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: retrained_ablation_validation_selected
- elapsed_seconds: 432.8286490626633
- exit_code: 0
- code_sha256: bc95289a076caa37f4c89ba1895886138246592a90ecd4a24ced36efe39e8758
- accuracy: 0.8384279475982532
- macro_f1: 0.6488388370242807
- weighted_f1: 0.8246939741843676
- mae: 0.8439401217846111
- pearson: 0.7721120933385821
- acc2_including_zero: 0.851528384279476
- weighted_f1_binary_including_zero: 0.8498758954368686
- acc2_excluding_zero: 0.8703703703703703
- weighted_f1_binary_excluding_zero: 0.8681257014590348
- acc7: 0.36681222707423583
- n: 229

开始：2026-11-15T19:55:02.429453+08:00

结束：2026-11-15T20:02:15.258294+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_mosi.py --ablation A2 --seed 1112 --checkpoint-format compact --output /root/expp/result/20261115_195502_429309_mosi_A2_full_seed1112
```
