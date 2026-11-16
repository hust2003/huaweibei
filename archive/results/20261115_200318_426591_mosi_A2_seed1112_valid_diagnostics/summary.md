# 20261115_200318_426591_mosi_A2_seed1112_valid_diagnostics

- experiment_id: 20261115_200318_426591_mosi_A2_seed1112_valid_diagnostics
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: fixed_checkpoint_missingness_and_uncertainty_diagnostics
- elapsed_seconds: 130.57949931174517
- exit_code: 0
- code_sha256: ec4df24e1a9446a143007639bb9d71e4e933c1348d16b55b9e45690466fafca1

开始：2026-11-15T20:03:18.426725+08:00

结束：2026-11-15T20:05:29.006405+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/diagnose_research.py --checkpoint /root/expp/result/20261115_195502_429309_mosi_A2_full_seed1112/checkpoints/best_joint.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_200318_426591_mosi_A2_seed1112_valid_diagnostics
```
