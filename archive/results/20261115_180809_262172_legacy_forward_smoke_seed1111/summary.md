# 20261115_180809_262172_legacy_forward_smoke_seed1111

- experiment_id: 20261115_180809_262172_legacy_forward_smoke_seed1111
- status: succeeded
- seed: 1111
- mask_seed: None
- split: valid
- evaluation_object: single_checkpoint_smoke
- elapsed_seconds: 15.042434766888618
- exit_code: 0
- code_sha256: 7bd9e4c841307c3f449d2894bac1c04a42918ac9556952bf87cd3757cc5dfd43
- accuracy: 0.5
- macro_f1: 0.41904761904761906
- weighted_f1: 0.4214285714285714
- mae: 0.7094902470707893
- pearson: 0.7187242994513839
- n: 8

开始：2026-11-15T18:08:09.262335+08:00

结束：2026-11-15T18:08:24.305031+08:00

```bash
.venv/bin/python -u scripts/evaluate_legacy.py --limit 8 --device cuda --output /root/expp/result/20261115_180809_262172_legacy_forward_smoke_seed1111
```
