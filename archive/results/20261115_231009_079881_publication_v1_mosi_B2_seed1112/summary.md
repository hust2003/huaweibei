# 20261115_231009_079881_publication_v1_mosi_B2_seed1112

- experiment_id: 20261115_231009_079881_publication_v1_mosi_B2_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 615.8639568500221
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8122270742358079
- macro_f1: 0.554531490015361
- weighted_f1: 0.788119050972974
- mae: 0.7261034163959552
- pearson: 0.7929966974722673
- acc2_including_zero: 0.8427947598253275
- weighted_f1_binary_including_zero: 0.8430619888468136
- acc2_excluding_zero: 0.8611111111111112
- weighted_f1_binary_excluding_zero: 0.8606701940035274
- acc7: 0.4585152838427948
- n: 229

开始：2026-11-15T23:10:09.080021+08:00

结束：2026-11-15T23:20:24.944175+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B2 --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_231009_079881_publication_v1_mosi_B2_seed1112
```
