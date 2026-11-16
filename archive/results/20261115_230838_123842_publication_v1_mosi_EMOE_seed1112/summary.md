# 20261115_230838_123842_publication_v1_mosi_EMOE_seed1112

- experiment_id: 20261115_230838_123842_publication_v1_mosi_EMOE_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 739.1239507161081
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.7816593886462883
- macro_f1: 0.5338328228054198
- weighted_f1: 0.7586670142088601
- mae: 0.7595948930179057
- pearson: 0.783861439099316
- acc2_including_zero: 0.8165938864628821
- weighted_f1_binary_including_zero: 0.8171864515263195
- acc2_excluding_zero: 0.8287037037037037
- weighted_f1_binary_excluding_zero: 0.8285796495026859
- acc7: 0.3930131004366812
- n: 229

开始：2026-11-15T23:08:38.123976+08:00

结束：2026-11-15T23:20:57.248116+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMOE --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_230838_123842_publication_v1_mosi_EMOE_seed1112
```
