# 20261116_024523_883685_publication_v1_mosei_B0_seed1111

- experiment_id: 20261116_024523_883685_publication_v1_mosei_B0_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 3442.248524758965
- exit_code: 0
- code_sha256: 5da9d96f065f54e82936bad9ab02fca2b03472d355b8d725f2422c89367d1720
- accuracy: 0.6584714056654195
- macro_f1: 0.4892136411820159
- weighted_f1: 0.5727846775397684
- mae: 0.5087042271166683
- pearson: 0.7544043517970582
- acc2_including_zero: 0.8059861036878675
- weighted_f1_binary_including_zero: 0.8137588154178167
- acc2_excluding_zero: 0.8567454798331016
- weighted_f1_binary_excluding_zero: 0.8574139810707414
- acc7: 0.5510422234099412
- n: 1871

开始：2026-11-16T02:45:23.883835+08:00

结束：2026-11-16T03:42:46.132576+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model B0 --seed 1111 --dataset mosei --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_024523_883685_publication_v1_mosei_B0_seed1111
```
