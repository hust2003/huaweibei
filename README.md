# huaweibei：多模态情感分析研究归档

本仓库保存华为杯多模态情感分析项目转向 `Multimedia Systems` 论文研究的一轮完整归档，包括可见对话、代码、实验结果、审计文件和英文工作稿。

迁移到新机器时，优先阅读根目录的 [完整对话历史](ALL_CONVERSATION_HISTORY.md) 和 [完整项目交接](COMPLETE_PROJECT_HANDOFF.md)。这两个文件放在仓库根目录，避免进入 `archive/` 后难以查找。

## 本轮结论

本轮实验全部使用验证集开发，公开 test 集没有用于模型选择或最终结论。

### MOSI

MOSI 完成了 11 种方法/消融配置，每种 3 个训练种子，在 127 个固定缺失条件上进行统一评估。共重算 959,739 条逐样本预测，指标审计最大误差为 `4.44e-16`，共同训练前 16 个 epoch 的实际请求掩码逐 ID、逐 bit 一致。

| 方法 | Clean MAE | 缺失条件平均 MAE | 缺失条件平均 Nonzero Acc-2 |
| --- | ---: | ---: | ---: |
| LF（observed-pooling late fusion） | 0.7168 ± 0.0031 | 0.8318 ± 0.0038 | 82.808 ± 0.701% |
| P0（点式补全/专家参考） | 0.7174 ± 0.0101 | 0.8391 ± 0.0029 | 81.533 ± 0.712% |
| B0（可观测上下文补全） | 0.7201 ± 0.0030 | 0.8425 ± 0.0151 | 81.207 ± 0.500% |
| EMT-DLFR | 0.7009 ± 0.0069 | 0.8348 ± 0.0111 | 81.260 ± 0.668% |
| MulT | 0.7031 ± 0.0153 | 0.8376 ± 0.0143 | 81.546 ± 0.366% |
| TFR-Net | 0.7576 ± 0.0380 | 0.8682 ± 0.0308 | 81.510 ± 0.215% |
| EMOE | 0.7483 ± 0.0097 | 0.8678 ± 0.0141 | 78.709 ± 2.135% |

当前证据没有支持复杂补全、上下文或连续方差路由稳定优于普通融合。这个负结果必须保留，不能宣称当前方法已经超过基线或达到 SOTA。

### MOSEI

LF、P0、B0、EMT-DLFR 各完成 3 个训练种子；真实模型接口、梯度和严格重载检查通过，固定验证掩码已生成。Clean 验证 MAE 为：B0 `0.5132 ± 0.0040`、P0 `0.5143 ± 0.0042`、EMT `0.5144 ± 0.0011`、LF `0.5194 ± 0.0071`。统一缺失评估因额度限制中断，因此不能把这些 clean 数字写成完整 MOSEI 鲁棒性结论。

## 归档内容

- [`archive/README.md`](archive/README.md)：归档说明与实验边界
- [`archive/conversation/ALL_VISIBLE_DIALOGUE_HISTORY.md`](archive/conversation/ALL_VISIBLE_DIALOGUE_HISTORY.md)：893 条完整可见 user/assistant 对话
- [`archive/results/`](archive/results/)：所有非权重结果、CSV、JSON、日志、图表、固定掩码和审计文件
- [`archive/research/`](archive/research/)：研究方案、协议、方法取舍和基线审计
- [`archive/scripts/`](archive/scripts/)：训练、评估、验证、汇总和复现实验脚本
- [`archive/paper/manuscript_working.md`](archive/paper/manuscript_working.md)：英文工作稿
- [`archive/ARCHIVE_MANIFEST.json`](archive/ARCHIVE_MANIFEST.json)：文件 SHA-256 清单

## 文件范围

本仓库没有上传 `.pt` 权重、预训练模型、原始数据集、缓存或大型模型二进制。这些文件仍在 AutoDL 数据盘。外部基线只保留已审阅的文本源码和 provenance，不包含第三方权重。

本地运行时，绝对路径需要按实际机器调整；所有实验运行目录原本位于 AutoDL 数据盘。当前研究目标已按用户要求暂停，没有向期刊或其他外部系统提交论文。
