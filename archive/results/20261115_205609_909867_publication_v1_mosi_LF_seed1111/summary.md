# 20261115_205609_909867_publication_v1_mosi_LF_seed1111

- experiment_id: 20261115_205609_909867_publication_v1_mosi_LF_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 633.6106796823442
- exit_code: 0
- code_sha256: e1425bf589be610840069039ce248fa8a059afa6575d77ed189d64fd503057d8
- accuracy: 0.834061135371179
- macro_f1: 0.5697851697851698
- weighted_f1: 0.809267446822032
- mae: 0.7167155333514037
- pearson: 0.7993008293370013
- acc2_including_zero: 0.8646288209606987
- weighted_f1_binary_including_zero: 0.8647467564498132
- acc2_excluding_zero: 0.8842592592592593
- weighted_f1_binary_excluding_zero: 0.8837864516756914
- acc7: 0.4104803493449782
- n: 229

开始：2026-11-15T20:56:09.910080+08:00

结束：2026-11-15T21:06:43.520973+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model LF --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_205609_909867_publication_v1_mosi_LF_seed1111
```
