# 20261115_200505_237057_mosi_A3_full_seed1113

- experiment_id: 20261115_200505_237057_mosi_A3_full_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: retrained_ablation_validation_selected
- elapsed_seconds: 509.89914302900434
- exit_code: 0
- code_sha256: d6f2fbcf70705b2bed8d9a79362204c9e151e499a33aa3d6d2d999574ae10c2d
- accuracy: 0.7947598253275109
- macro_f1: 0.6629643161612471
- weighted_f1: 0.8022642966432824
- mae: 0.7915950314544434
- pearson: 0.7712282122473021
- acc2_including_zero: 0.8253275109170306
- weighted_f1_binary_including_zero: 0.8228987423666005
- acc2_excluding_zero: 0.8379629629629629
- weighted_f1_binary_excluding_zero: 0.834912983257803
- acc7: 0.37554585152838427
- n: 229

开始：2026-11-15T20:05:05.237168+08:00

结束：2026-11-15T20:13:35.136442+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_mosi.py --ablation A3 --seed 1113 --checkpoint-format compact --output /root/expp/result/20261115_200505_237057_mosi_A3_full_seed1113
```
