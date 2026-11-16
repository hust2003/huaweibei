# 20261116_000240_632035_publication_v1_mosi_B3_seed1113

- experiment_id: 20261116_000240_632035_publication_v1_mosi_B3_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 620.5824753902853
- exit_code: 0
- code_sha256: 76b6c4f94a5f3dff2bf262dcd948b20bbd67fa6748a6a66a1cabfe0593721582
- accuracy: 0.8209606986899564
- macro_f1: 0.5606674382716049
- weighted_f1: 0.7969179605369562
- mae: 0.7200337533765843
- pearson: 0.7880926435461839
- acc2_including_zero: 0.8471615720524017
- weighted_f1_binary_including_zero: 0.8477628128932491
- acc2_excluding_zero: 0.8703703703703703
- weighted_f1_binary_excluding_zero: 0.8701766381766382
- acc7: 0.4585152838427948
- n: 229

开始：2026-11-16T00:02:40.632196+08:00

结束：2026-11-16T00:13:01.214871+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model B3 --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261116_000240_632035_publication_v1_mosi_B3_seed1113
```
