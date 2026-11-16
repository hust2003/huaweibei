# 20261115_220814_074929_publication_v1_mosi_TFR_1111_fixed_valid_reaudited

- experiment_id: 20261115_220814_074929_publication_v1_mosi_TFR_1111_fixed_valid_reaudited
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_fixed_validation_mask_evaluation
- elapsed_seconds: 17.47255028411746
- exit_code: 0
- code_sha256: c0c08c9f20c4249b5366224033a3c3286235cb848763c1ebedde77adf23b550c

开始：2026-11-15T22:08:14.075396+08:00

结束：2026-11-15T22:08:31.548642+08:00

```bash
.venv/bin/python -u scripts/evaluate_publication.py --checkpoint result/20261115_211657_215409_publication_v1_mosi_TFR_seed1111/checkpoints/best.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --reuse-completed result/20261115_214913_805054_publication_v1_mosi_TFR_1111_fixed_valid --output /root/expp/result/20261115_220814_074929_publication_v1_mosi_TFR_1111_fixed_valid_reaudited
```
