# 20261115_200622_477487_mosi_A0_seed1111_router_variance_interventions

- experiment_id: 20261115_200622_477487_mosi_A0_seed1111_router_variance_interventions
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: fixed_model_router_variance_intervention
- elapsed_seconds: 50.2289544865489
- exit_code: 0
- code_sha256: 6252e7556d439aaa9ce4b8fe6ea5e2af024526a724667287f86efde7a29e4404

开始：2026-11-15T20:06:22.477645+08:00

结束：2026-11-15T20:07:12.706812+08:00

```bash
.venv/bin/python -u scripts/diagnose_routing_variance.py --checkpoint result/20261115_183818_635299_mosi_A0_full_seed1111/checkpoints/best_joint.pt --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --output /root/expp/result/20261115_200622_477487_mosi_A0_seed1111_router_variance_interventions
```
