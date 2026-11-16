# 20261115_230002_795925_publication_v1_mosi_B0_seed1112

- experiment_id: 20261115_230002_795925_publication_v1_mosi_B0_seed1112
- status: succeeded
- seed: 1112
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 601.209923479706
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.7991266375545851
- macro_f1: 0.5454683635258191
- weighted_f1: 0.7754935721530504
- mae: 0.7217114074440372
- pearson: 0.796127433694465
- acc2_including_zero: 0.8296943231441049
- weighted_f1_binary_including_zero: 0.8301177601132198
- acc2_excluding_zero: 0.8472222222222222
- weighted_f1_binary_excluding_zero: 0.8468691226499772
- acc7: 0.45414847161572053
- n: 229

开始：2026-11-15T23:00:02.796078+08:00

结束：2026-11-15T23:10:04.006230+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B0 --seed 1112 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_230002_795925_publication_v1_mosi_B0_seed1112
```
