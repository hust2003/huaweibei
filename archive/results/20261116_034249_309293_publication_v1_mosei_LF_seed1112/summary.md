# 20261116_034249_309293_publication_v1_mosei_LF_seed1112

- experiment_id: 20261116_034249_309293_publication_v1_mosei_LF_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 2776.244905229658
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.652592196686264
- macro_f1: 0.4857068905551107
- weighted_f1: 0.5668540002208136
- mae: 0.5176672617559391
- pearson: 0.7506625042235582
- acc2_including_zero: 0.8161411010154997
- weighted_f1_binary_including_zero: 0.8219407252789481
- acc2_excluding_zero: 0.849095966620306
- weighted_f1_binary_excluding_zero: 0.8491299500711861
- acc7: 0.5462319615179049
- n: 1871

开始：2026-11-16T03:42:49.309408+08:00

结束：2026-11-16T04:29:05.554430+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model LF --seed 1112 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_034249_309293_publication_v1_mosei_LF_seed1112
```
