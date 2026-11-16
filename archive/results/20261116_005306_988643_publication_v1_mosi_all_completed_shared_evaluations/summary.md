# 20261116_005306_988643_publication_v1_mosi_all_completed_shared_evaluations

- experiment_id: 20261116_005306_988643_publication_v1_mosi_all_completed_shared_evaluations
- status: succeeded
- seed: None
- mask_seed: None
- split: valid
- evaluation_object: publication_evaluation_controller
- elapsed_seconds: 200.50653755664825
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db

开始：2026-11-16T00:53:06.988791+08:00

结束：2026-11-16T00:56:27.495550+08:00

```bash
.venv/bin/python -u scripts/run_publication_evaluations.py --training-stage result/20261115_205604_398774_publication_v1_mosi_foundation_three_seed_stage --training-stage result/20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage --training-stage result/20261115_213800_075217_publication_v1_mosi_EMT_three_seed_stage --training-stage result/20261115_215326_243723_publication_v1_mosi_context_four_controls_three_seed_stage --training-stage result/20261115_223035_266476_publication_v1_mosi_EMOE_three_seed_stage --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261116_005306_988643_publication_v1_mosi_all_completed_shared_evaluations
```
