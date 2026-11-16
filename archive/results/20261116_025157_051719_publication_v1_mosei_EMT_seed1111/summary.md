# 20261116_025157_051719_publication_v1_mosei_EMT_seed1111

- experiment_id: 20261116_025157_051719_publication_v1_mosei_EMT_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 4013.5437003709376
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6606092998396579
- macro_f1: 0.4919756336305709
- weighted_f1: 0.573255543484887
- mae: 0.5144866709480433
- pearson: 0.7537921279308912
- acc2_including_zero: 0.831640833778728
- weighted_f1_binary_including_zero: 0.8352277727034423
- acc2_excluding_zero: 0.8595271210013908
- weighted_f1_binary_excluding_zero: 0.8583435503999299
- acc7: 0.5398182789951897
- n: 1871

开始：2026-11-16T02:51:57.051878+08:00

结束：2026-11-16T03:58:50.595776+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMT --seed 1111 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_025157_051719_publication_v1_mosei_EMT_seed1111
```
