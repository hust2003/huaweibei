# 20261115_185111_669388_mosi_A0_seed1111_valid_diagnostics

- experiment_id: 20261115_185111_669388_mosi_A0_seed1111_valid_diagnostics
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: fixed_checkpoint_missingness_and_uncertainty_diagnostics
- elapsed_seconds: 132.6178217791021
- exit_code: 0
- code_sha256: 566b766e075535cd26adbdf929af369e95e81d8e282ec670619dcf98c5e07b58

开始：2026-11-15T18:51:11.669542+08:00

结束：2026-11-15T18:53:24.287583+08:00

```bash
.venv/bin/python -u scripts/diagnose_research.py --checkpoint result/20261115_183818_635299_mosi_A0_full_seed1111/checkpoints/best_joint.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_185111_669388_mosi_A0_seed1111_valid_diagnostics
```
