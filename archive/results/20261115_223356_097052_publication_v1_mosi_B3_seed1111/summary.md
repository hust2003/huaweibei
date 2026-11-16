# 20261115_223356_097052_publication_v1_mosi_B3_seed1111

- experiment_id: 20261115_223356_097052_publication_v1_mosi_B3_seed1111
- status: succeeded
- seed: 1111
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 959.2270377352834
- exit_code: 0
- code_sha256: 84246ed5e117ceeb63bd7f4cd21b6d4db1b068a27bbf863bc47650463e357c60
- accuracy: 0.7903930131004366
- macro_f1: 0.5396687610229277
- weighted_f1: 0.767242698874795
- mae: 0.7096429871726684
- pearson: 0.8020030078361591
- acc2_including_zero: 0.8209606986899564
- weighted_f1_binary_including_zero: 0.8216650093892347
- acc2_excluding_zero: 0.8379629629629629
- weighted_f1_binary_excluding_zero: 0.8378456143944326
- acc7: 0.44541484716157204
- n: 229

开始：2026-11-15T22:33:56.097273+08:00

结束：2026-11-15T22:49:55.324573+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B3 --seed 1111 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_223356_097052_publication_v1_mosi_B3_seed1111
```
