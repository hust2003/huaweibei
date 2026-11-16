# 20261115_220124_248128_publication_v1_mosi_EMT_seed1111

- experiment_id: 20261115_220124_248128_publication_v1_mosi_EMT_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1376.173920173198
- exit_code: 0
- code_sha256: c7baf6998e6a5beb3b425788d67697375a2e168e40272a092991ddd5271cab18
- accuracy: 0.8122270742358079
- macro_f1: 0.555182467631168
- weighted_f1: 0.7882846409241429
- mae: 0.6929332983789876
- pearson: 0.8103780482643859
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8475415795887871
- acc2_excluding_zero: 0.8611111111111112
- weighted_f1_binary_excluding_zero: 0.8609035409035409
- acc7: 0.4410480349344978
- n: 229

开始：2026-11-15T22:01:24.248295+08:00

结束：2026-11-15T22:24:20.422405+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMT --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_220124_248128_publication_v1_mosi_EMT_seed1111
```
