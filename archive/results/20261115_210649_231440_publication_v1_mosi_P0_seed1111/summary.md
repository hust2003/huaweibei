# 20261115_210649_231440_publication_v1_mosi_P0_seed1111

- experiment_id: 20261115_210649_231440_publication_v1_mosi_P0_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 1134.3118687532842
- exit_code: 0
- code_sha256: 35c2a19e4b367dd103a8644bf7042f0bbccd1ef8dcdfc235c75958bae61b45b6
- accuracy: 0.8122270742358079
- macro_f1: 0.554531490015361
- weighted_f1: 0.788119050972974
- mae: 0.7121817653827922
- pearson: 0.798434416007052
- acc2_including_zero: 0.8427947598253275
- weighted_f1_binary_including_zero: 0.8430619888468136
- acc2_excluding_zero: 0.8611111111111112
- weighted_f1_binary_excluding_zero: 0.8606701940035274
- acc7: 0.43231441048034935
- n: 229

开始：2026-11-15T21:06:49.231731+08:00

结束：2026-11-15T21:25:43.543878+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model P0 --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_210649_231440_publication_v1_mosi_P0_seed1111
```
