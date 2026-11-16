# 20261116_005224_313236_publication_v1_mosi_EMOE_1111_fixed_valid_canonical_reaudited

- experiment_id: 20261116_005224_313236_publication_v1_mosi_EMOE_1111_fixed_valid_canonical_reaudited
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_fixed_validation_mask_evaluation
- elapsed_seconds: 20.90840622037649
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db

开始：2026-11-16T00:52:24.313394+08:00

结束：2026-11-16T00:52:45.221989+08:00

```bash
.venv/bin/python -u scripts/evaluate_publication.py --checkpoint result/20261115_230219_908799_publication_v1_mosi_EMOE_seed1111/checkpoints/best.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --reuse-completed result/20261115_230842_856528_publication_v1_mosi_EMOE_1111_fixed_valid --output /root/expp/result/20261116_005224_313236_publication_v1_mosi_EMOE_1111_fixed_valid_canonical_reaudited
```
