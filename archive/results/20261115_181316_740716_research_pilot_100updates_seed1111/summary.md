# 20261115_181316_740716_research_pilot_100updates_seed1111

- experiment_id: 20261115_181316_740716_research_pilot_100updates_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: train
- evaluation_object: competition_warmstart_engineering_only
- elapsed_seconds: 73.55987273156643
- exit_code: 0
- code_sha256: 3f21cca8ec1742ce85c959020ada811c6bfd7663f4ef5e1854c43c4f1ad42fa9

开始：2026-11-15T18:13:16.740878+08:00

结束：2026-11-15T18:14:30.300949+08:00

```bash
.venv/bin/python -u scripts/pilot_research.py --init-checkpoint legacy_inference/weights/seed_1111/best_joint.pt --updates 100 --output /root/expp/result/20261115_181316_740716_research_pilot_100updates_seed1111
```
