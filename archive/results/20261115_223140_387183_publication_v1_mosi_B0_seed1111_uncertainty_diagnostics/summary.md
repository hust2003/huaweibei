# 20261115_223140_387183_publication_v1_mosi_B0_seed1111_uncertainty_diagnostics

- experiment_id: 20261115_223140_387183_publication_v1_mosi_B0_seed1111_uncertainty_diagnostics
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: descriptive_uncertainty_and_routing_diagnostics
- elapsed_seconds: 114.8637642711401
- exit_code: 0
- code_sha256: b2c47de1e385cc2dd52e21c7da70aef64f9438db9bf1efe74bd01ea3cc76af1b

开始：2026-11-15T22:31:40.387467+08:00

结束：2026-11-15T22:33:35.251545+08:00

```bash
.venv/bin/python -u scripts/diagnose_research.py --checkpoint result/20261115_220131_192594_publication_v1_mosi_B0_seed1111/checkpoints/best.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_223140_387183_publication_v1_mosi_B0_seed1111_uncertainty_diagnostics
```
