# 20261116_005649_118730_publication_v1_mosi_full_development_summary

- experiment_id: 20261116_005649_118730_publication_v1_mosi_full_development_summary
- status: succeeded
- seed: None
- mask_seed: None
- split: valid
- evaluation_object: matched_seed_publication_summary
- elapsed_seconds: 40.66959089040756
- exit_code: 0
- code_sha256: 66f6f32b5dfa0baa2fb33de569c16a0c77c0f7853999a5264cb9b746d83879db

开始：2026-11-16T00:56:49.118887+08:00

结束：2026-11-16T00:57:29.788724+08:00

```bash
.venv/bin/python -u scripts/summarize_publication.py --evaluation-stage result/20261116_005306_988643_publication_v1_mosi_all_completed_shared_evaluations --mask-dir result/20261115_184327_815531_mosi_valid_fixed_masks --models TEXT LF P0 B0 B2 B3 BZ TFR EMT EMOE --comparisons P0:LF B0:LF B0:P0 B0:BZ B0:B3 B3:B2 EMT:LF B0:EMT B0:TFR B0:EMOE --output /root/expp/result/20261116_005649_118730_publication_v1_mosi_full_development_summary
```
