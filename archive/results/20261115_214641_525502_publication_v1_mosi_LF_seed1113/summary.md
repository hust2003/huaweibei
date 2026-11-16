# 20261115_214641_525502_publication_v1_mosi_LF_seed1113

- experiment_id: 20261115_214641_525502_publication_v1_mosi_LF_seed1113
- status: succeeded
- seed: 1113
- mask_seed: 20261115
- split: valid
- evaluation_object: publication_common_backbone_validation_selected
- elapsed_seconds: 571.4832228086889
- exit_code: 0
- code_sha256: eac45bcfff45737bf8ea3a8d060077eeda11687f4abd346d18540c25dedf3bea
- accuracy: 0.834061135371179
- macro_f1: 0.5687683672474547
- weighted_f1: 0.808769459573916
- mae: 0.7137401205646159
- pearson: 0.7993535460932855
- acc2_including_zero: 0.8602620087336245
- weighted_f1_binary_including_zero: 0.8600005146426258
- acc2_excluding_zero: 0.8842592592592593
- weighted_f1_binary_excluding_zero: 0.8833096576287237
- acc7: 0.43231441048034935
- n: 229

开始：2026-11-15T21:46:41.525677+08:00

结束：2026-11-15T21:56:13.009122+08:00

```bash
/root/expp/.venv/bin/python -u /root/expp/scripts/train_publication.py --model LF --seed 1113 --dataset mosi --protocol /root/expp/research/configs/publication_v1.json --output /root/expp/result/20261115_214641_525502_publication_v1_mosi_LF_seed1113
```
