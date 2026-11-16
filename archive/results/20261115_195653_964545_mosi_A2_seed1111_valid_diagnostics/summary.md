# 20261115_195653_964545_mosi_A2_seed1111_valid_diagnostics

- experiment_id: 20261115_195653_964545_mosi_A2_seed1111_valid_diagnostics
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: fixed_checkpoint_missingness_and_uncertainty_diagnostics
- elapsed_seconds: 128.10418464243412
- exit_code: 0
- code_sha256: bc95289a076caa37f4c89ba1895886138246592a90ecd4a24ced36efe39e8758

开始：2026-11-15T19:56:53.964657+08:00

结束：2026-11-15T19:59:02.068959+08:00

```bash
.venv/bin/python -u scripts/diagnose_research.py --checkpoint result/20261115_194854_471948_mosi_A2_full_seed1111/checkpoints/best_joint.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_195653_964545_mosi_A2_seed1111_valid_diagnostics
```
