# 20261115_232102_442553_publication_v1_mosi_EMOE_seed1113

- experiment_id: 20261115_232102_442553_publication_v1_mosi_EMOE_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 589.8672030158341
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.7467248908296943
- macro_f1: 0.5068294100552165
- weighted_f1: 0.7241522407038676
- mae: 0.7430397572085327
- pearson: 0.7893374157953648
- acc2_including_zero: 0.7641921397379913
- weighted_f1_binary_including_zero: 0.7645929832702205
- acc2_excluding_zero: 0.7916666666666666
- weighted_f1_binary_excluding_zero: 0.7904065581034674
- acc7: 0.4497816593886463
- n: 229

开始：2026-11-15T23:21:02.442700+08:00

结束：2026-11-15T23:30:52.310088+08:00

```bash
/root/expp/.venv/bin/python -u scripts/train_external_baseline.py --model EMOE --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_232102_442553_publication_v1_mosi_EMOE_seed1113
```
