# 20261115_223505_491218_publication_v1_mosi_B0_seed1111_variance_interventions

- experiment_id: 20261115_223505_491218_publication_v1_mosi_B0_seed1111_variance_interventions
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: fixed_weight_variance_input_interventions
- elapsed_seconds: 42.403806168586016
- exit_code: 0
- code_sha256: c2103b5a2375e678aa375d47ce67761723041896593cc82c55d44a8b4a5c72c0

开始：2026-11-15T22:35:05.491410+08:00

结束：2026-11-15T22:35:47.895450+08:00

```bash
.venv/bin/python -u scripts/diagnose_routing_variance.py --checkpoint result/20261115_220131_192594_publication_v1_mosi_B0_seed1111/checkpoints/best.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_223505_491218_publication_v1_mosi_B0_seed1111_variance_interventions
```
