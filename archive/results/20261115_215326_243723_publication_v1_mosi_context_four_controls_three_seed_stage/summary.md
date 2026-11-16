# 20261115_215326_243723_publication_v1_mosi_context_four_controls_three_seed_stage

- experiment_id: 20261115_215326_243723_publication_v1_mosi_context_four_controls_three_seed_stage
- status: succeeded
- seed: None
- mask_seed: 20261115
- split: valid
- evaluation_object: exploratory_context_completion_paired_stage
- elapsed_seconds: 8888.983429607004
- exit_code: 0
- code_sha256: fbbf8f156a06745264cdbbdaf53830ea7562d97a65f8b3ad6b7bba905edcec57

开始：2026-11-15T21:53:26.243901+08:00

结束：2026-11-16T00:21:35.227544+08:00

```bash
.venv/bin/python -u scripts/run_publication_stage.py --models B0 B2 B3 BZ --parallel 1 --dataset mosi --wait-for-stage result/20261115_205604_398774_publication_v1_mosi_foundation_three_seed_stage --output /root/expp/result/20261115_215326_243723_publication_v1_mosi_context_four_controls_three_seed_stage
```
