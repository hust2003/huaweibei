# 20261115_195556_114096_mosi_A3_full_seed1112

- experiment_id: 20261115_195556_114096_mosi_A3_full_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: retrained_ablation_validation_selected
- elapsed_seconds: 546.8599440306425
- exit_code: 0
- code_sha256: bc95289a076caa37f4c89ba1895886138246592a90ecd4a24ced36efe39e8758
- accuracy: 0.8209606986899564
- macro_f1: 0.6540921510183805
- weighted_f1: 0.8168102746991716
- mae: 0.7937069866790001
- pearson: 0.7674609704225763
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.848276158618696
- acc2_excluding_zero: 0.8796296296296297
- weighted_f1_binary_excluding_zero: 0.8797874717098425
- acc7: 0.37554585152838427
- n: 229

开始：2026-11-15T19:55:56.114949+08:00

结束：2026-11-15T20:05:02.976262+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_mosi.py --ablation A3 --seed 1112 --checkpoint-format compact --output /root/expp/result/20261115_195556_114096_mosi_A3_full_seed1112
```
