# 20261115_205609_910224_publication_v1_mosi_TEXT_seed1111

- experiment_id: 20261115_205609_910224_publication_v1_mosi_TEXT_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 753.041534870863
- exit_code: 0
- code_sha256: e1425bf589be610840069039ce248fa8a059afa6575d77ed189d64fd503057d8
- accuracy: 0.8165938864628821
- macro_f1: 0.5577571379428964
- weighted_f1: 0.7927895773340363
- mae: 0.7287096856670315
- pearson: 0.7906277654270042
- acc2_including_zero: 0.8427947598253275
- weighted_f1_binary_including_zero: 0.8435171876768766
- acc2_excluding_zero: 0.8657407407407407
- weighted_f1_binary_excluding_zero: 0.8656435090696727
- acc7: 0.4104803493449782
- n: 229

开始：2026-11-15T20:56:09.910435+08:00

结束：2026-11-15T21:08:42.952201+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model TEXT --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_205609_910224_publication_v1_mosi_TEXT_seed1111
```
