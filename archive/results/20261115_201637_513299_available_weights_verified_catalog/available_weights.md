# 当前可用权重

不需要重新上传。sum只作为参考；当前公开实验已有原始预训练权重和九个新训练的MOSI模型，比赛seed1111也已完成严格加载与完整valid复现。

| 权重 | 用途 | 大小（GB，十进制） | 格式 |
| --- | --- | ---: | --- |
| [competition_seed1111_best_joint](/root/autodl-tmp/expp/legacy_inference/weights/seed_1111/best_joint.pt) | 比赛模型推理复现 | 1.385 | full_state |
| [AutoDL_original_bert_large_uncased](/root/autodl-tmp/expp/data/pretrained/bert-large-uncased/pytorch_model.bin) | 公开实验原始预训练初始化 | 1.345 | original_pretrained |
| [MOSI_A0_seed1111](/root/autodl-tmp/expp/result/20261115_183818_635299_mosi_A0_full_seed1111/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 1.385 | full_state |
| [MOSI_A0_seed1112](/root/autodl-tmp/expp/result/20261115_184644_705250_mosi_A0_full_seed1112/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 1.385 | full_state |
| [MOSI_A0_seed1113](/root/autodl-tmp/expp/result/20261115_184651_418114_mosi_A0_full_seed1113/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 1.385 | full_state |
| [MOSI_A2_seed1111](/root/autodl-tmp/expp/result/20261115_194854_471948_mosi_A2_full_seed1111/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 0.653 | frozen_bert_reference_v1 |
| [MOSI_A2_seed1112](/root/autodl-tmp/expp/result/20261115_195502_429309_mosi_A2_full_seed1112/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 0.653 | frozen_bert_reference_v1 |
| [MOSI_A2_seed1113](/root/autodl-tmp/expp/result/20261115_200217_358782_mosi_A2_full_seed1113/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 0.653 | frozen_bert_reference_v1 |
| [MOSI_A3_seed1111](/root/autodl-tmp/expp/result/20261115_194854_470352_mosi_A3_full_seed1111/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 0.653 | frozen_bert_reference_v1 |
| [MOSI_A3_seed1112](/root/autodl-tmp/expp/result/20261115_195556_114096_mosi_A3_full_seed1112/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 0.653 | frozen_bert_reference_v1 |
| [MOSI_A3_seed1113](/root/autodl-tmp/expp/result/20261115_200505_237057_mosi_A3_full_seed1113/checkpoints/best_joint.pt) | 公开MOSI训练模型，valid选取、test未评估 | 0.653 | frozen_bert_reference_v1 |

A2/A3采用无损冻结参数引用格式，需保留本机原始BERT，使用`research/msa/checkpoint.py`的`load_research_checkpoint`恢复。共享冻结权重的SHA-256和省略键集均严格核对，已实测重载一致。它们是有效模型文件；其体积较小源于避免重复保存冻结BERT。

以上路径都指向数据盘；不复制新权重或下载新模型。逐文件SHA-256与验证运行记录保存在同目录CSV/JSON。
