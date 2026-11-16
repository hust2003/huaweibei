# 20261116_005156_377356_publication_v1_mosi_TFR_1112_fixed_valid_canonical_reaudited

- experiment_id: 20261116_005156_377356_publication_v1_mosi_TFR_1112_fixed_valid_canonical_reaudited
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_fixed_validation_mask_evaluation
- elapsed_seconds: 15.244651660323143
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db

开始：2026-11-16T00:51:56.377508+08:00

结束：2026-11-16T00:52:11.622360+08:00

```bash
.venv/bin/python -u scripts/evaluate_publication.py --checkpoint result/20261115_214710_013761_publication_v1_mosi_TFR_seed1112/checkpoints/best.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --reuse-completed result/20261115_222611_367176_publication_v1_mosi_TFR_1112_fixed_valid --output /root/expp/result/20261116_005156_377356_publication_v1_mosi_TFR_1112_fixed_valid_canonical_reaudited
```
