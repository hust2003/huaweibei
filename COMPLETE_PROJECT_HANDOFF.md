# 华为杯多模态情感分析项目：完整研究交接

更新时间：2026-11-16（Asia/Shanghai）。这是本轮工作的完整交接入口，适用于迁移到新的远程机器。先阅读本文件，再阅读根目录 `ALL_CONVERSATION_HISTORY.md`；后者逐条保存本轮全部可见 user/assistant 消息。

## 1. 用户目标和当前状态

用户希望把华为杯多模态情感分析比赛报告发展为一篇面向 Springer `Multimedia Systems` 的高水平英文论文。允许删减比赛内容、重做方法和补充实验，要求公开数据、强基线、多种子、缺失鲁棒性、机制验证、效率测量、图表、英文正文和复现材料都以证据为准。用户随后因额度限制明确要求停止实验。本研究目标目前暂停，没有向期刊投稿或向其他外部系统提交论文。

实验、代码、审计和可见对话已上传到：

- GitHub：`https://github.com/hust2003/huaweibei`
- 根目录完整对话：`ALL_CONVERSATION_HISTORY.md`
- 根目录本交接总结：`COMPLETE_PROJECT_HANDOFF.md`
- 根目录总 README：`README.md`
- 非权重实验归档：`archive/`

最新远程提交是 `8199b54 add complete results and conclusions to README`。权重、预训练模型、原始数据集和缓存没有上传，仍在原 AutoDL 数据盘。

## 2. 完整对话和材料在哪里

`ALL_CONVERSATION_HISTORY.md` 是从本地 Codex 会话记录逐条提取的全部可见 user/assistant 消息，共 893 条，按时间排序。`archive/conversation/ALL_VISIBLE_DIALOGUE_HISTORY.md` 是同一文件的归档副本。

系统和开发者内部指令没有写入公开对话文件；实验命令、日志、指标、配置和工具结果保存在 `archive/results/`、`archive/research/`、`archive/scripts/` 和原始项目文档中。

重要入口：

- `README.md`：最新项目总览、结果和论文边界。
- `archive/README.md`：归档内容与文件范围。
- `research/MOSI_DEVELOPMENT_DECISION_20261116.md`：MOSI 完整实验结论和跨数据集决策。
- `research/MULTIMEDIA_SYSTEMS_PUBLICATION_BLUEPRINT.md`：期刊研究方案。
- `research/PUBLICATION_PROTOCOL_V1.md`：共同实验协议。
- `paper/manuscript_working.md`：英文工作稿，尚不是投稿终稿。
- `archive/ARCHIVE_MANIFEST.json`：非权重归档文件的 SHA-256 清单。

## 3. 数据和存储

原 AutoDL 项目工作目录是 `/root/expp`，大文件实际位于 `/root/autodl-tmp/expp/`。工作区中的 `data/` 和 `result/` 是软链接。

已核验公开数据：

- MOSI：`data/public/mosi/aligned_50.pkl`，官方 train/valid/test 为 1284/229/686，音频 5 维、视觉 20 维。
- MOSEI：`data/public/mosei/aligned_50.pkl`，官方 train/valid/test 为 16326/1871/4659，音频 74 维、视觉 35 维。
- CH-SIMS：`data/public/ch_sims/unaligned_39.pkl`，已下载核验，但本轮没有正式训练。

BERT 使用 AutoDL 公共资源中的本地 `bert-base-uncased`；没有把比赛微调 checkpoint 作为公开基准的预训练初始化。学术加速本轮未启用。没有重新下载冗余 BERT。

## 4. 固定共同协议

配置：`research/configs/publication_v1.json`。

- BERT-base，全部层可训练；d_model=256。
- 回归 SmoothL1；clean/corrupt 权重 0.35/1。
- 40 epoch 上限，early stopping=8，按 clean validation MAE 选 checkpoint。
- batch size 8，gradient accumulation 4；AdamW、warmup/cosine、梯度裁剪。
- 训练缺失掩码按 sample ID、epoch、mask seed 生成，与模型、batch 排列和 dropout RNG 无关；每轮保存 packed mask trace。
- 训练缺失率 0.05–0.5；T/A/V/TA/TV/AV/TAV 等权；single block、multi block、random positions；同步和异步训练机制按协议记录。
- 共同验证网格为 clean + 3 种机制 × 7 模式 × 6 缺失率，共 127 条件。自然缺失与人工遮挡分开，人工遮挡且原始观测的位置才是重建监督目标。
- 本轮所有公开结果均是 validation development；test 没有用于模型选择或本轮结论。

## 5. MOSI 完整结果

来源：`archive/results/20261116_014722_465548_publication_v1_mosi_eleven_methods_development_summary/`。

11 种方法/消融，每种 3 个训练 seed，共 33 个 checkpoint。127 条固定条件，959,739 条预测已重算；指标最大误差 `4.44e-16`；共同训练前 16 个 epoch 的实际请求掩码逐 ID、逐 bit 一致。

| 方法 | Clean MAE | 缺失条件平均 MAE | 缺失条件平均 Nonzero Acc-2 |
| --- | ---: | ---: | ---: |
| LF observed-pooling late fusion | 0.7168 ± 0.0031 | 0.8318 ± 0.0038 | 82.808 ± 0.701% |
| P0 点式补全/专家参考 | 0.7174 ± 0.0101 | 0.8391 ± 0.0029 | 81.533 ± 0.712% |
| B0 可观测上下文补全 | 0.7201 ± 0.0030 | 0.8425 ± 0.0151 | 81.207 ± 0.500% |
| B2 上下文 + MSE、无方差路由 | 0.7244 ± 0.0044 | 0.8456 ± 0.0108 | 81.320 ± 0.283% |
| B3 上下文 + NLL、无方差路由 | 0.7187 ± 0.0084 | 0.8428 ± 0.0161 | 81.321 ± 0.497% |
| BZ 上下文计算但信息置零 | 0.7203 ± 0.0056 | 0.8390 ± 0.0073 | 81.722 ± 0.693% |
| EMT-DLFR | 0.7009 ± 0.0069 | 0.8348 ± 0.0111 | 81.260 ± 0.668% |
| MulT | 0.7031 ± 0.0153 | 0.8376 ± 0.0143 | 81.546 ± 0.366% |
| TFR-Net | 0.7576 ± 0.0380 | 0.8682 ± 0.0308 | 81.510 ± 0.215% |
| EMOE | 0.7483 ± 0.0097 | 0.8678 ± 0.0141 | 78.709 ± 2.135% |
| TEXT | 0.7312 ± 0.0029 | 0.8494 ± 0.0030 | 81.625 ± 0.227% |

### MOSI 结论

1. 当前复杂模型 P0/B0 没有超过普通 LF；不能写成当前方法已优于简单基线。
2. B0 相对 B3、B2 的收益不稳定；连续方差路由没有显示稳定下游收益。
3. 方差在上下文模型中可变，并与潜表示重建误差呈正相关，但固定路由干预对最终回归影响很小，不能把它称作已验证的不确定性路由。
4. B0 相对 BZ 没有稳定收益，不能由“上下文补全解决同步空洞常量条件”推出任务收益。
5. EMT-DLFR 和 MulT 的 clean MAE 较好，但在缺失条件平均 Acc-2 上仍未胜过 LF；外部结果是共同协议适配，不是原论文数字复现。
6. 这些负结果必须保留。不能通过挑选最好 seed、只报 MAE 或只报某个缺失率来制造优势。

## 6. MOSEI 已完成和未完成部分

来源：

- 训练阶段：`archive/results/20261116_015516_772463_publication_v1_mosei_core_four_methods_three_seed_stage/`
- 固定验证掩码：`archive/results/20261116_015101_719900_publication_v1_mosei_valid_fixed_masks/`
- 真实接口验证：`archive/results/20261116_015328_649025_publication_v1_mosei_four_model_interface_validation/`

LF、P0、B0、EMT-DLFR 各 3 个训练 seed 已完成。Clean validation MAE：

- B0：0.5132 ± 0.0040
- P0：0.5143 ± 0.0042
- EMT-DLFR：0.5144 ± 0.0011
- LF：0.5194 ± 0.0071

这些只是 clean validation 结果。统一 127 条件缺失评估在用户因额度限制要求停止时中断，部分 LF seed1111 评估文件已保留，但不能称为完整 MOSEI 鲁棒性结果。MOSEI test 未评估。

## 7. 已验证的代码和外部基线

已实现并验证：

- `research/msa/model.py`：点式补全、异方差输出、7 专家、上下文 completion 版本。
- `research/msa/baselines.py`：TEXT 和 observed-pooling LF 基线。
- `research/msa/external_baselines.py`：TFR-Net 适配。
- `research/msa/external_emt.py`：EMT-DLFR 适配。
- `research/msa/external_emoe.py`：EMOE 完整大路由器适配，约 3.17 亿参数，其中路由器约 1.97 亿。
- `research/msa/external_mult.py`：MulT 作者结构适配。
- `scripts/run_recorded.py`：每次运行保存命令、数据哈希、源码快照、环境、日志和状态。
- `scripts/evaluate_publication.py`、`scripts/summarize_publication.py`：固定掩码评估和逐预测审计。
- `scripts/validate_*`：真实 BERT 梯度、AMP、缺失监督、严格 checkpoint 重载检查。

TFR-Net、EMT-DLFR、EMOE、MulT 的作者源码均保存了 commit/provenance 和适配说明。HME 的源码审阅发现其推理使用同 batch 其他样本的相似表示，因此没有默默纳入独立样本主表。

## 8. 论文状态

英文工作稿：`paper/manuscript_working.md`。

已有：引言、问题定义、缺失掩码公式、点式补全公式、损失函数、实验协议、MOSI 开发结果和限制说明。尚未完成：最终方法冻结、跨数据集完整缺失结果、正式 test、效率独占 GPU 测量、最终图表、结构化摘要、最终 related work 和投稿格式。

依据当前证据，论文应收窄为“结构化局部缺失下的可复核评估与补全/融合对照”，而不是声称“异方差补全 + 不确定性路由”已经被证明优于现有方法。若恢复研究，应先根据 MOSEI 缺失结果决定是否删去或重设复杂模块。

## 9. 迁移到新远程机

克隆仓库后：

```bash
git clone https://github.com/hust2003/huaweibei.git
cd huaweibei
sed -n '1,240p' COMPLETE_PROJECT_HANDOFF.md
sed -n '1,120p' ALL_CONVERSATION_HISTORY.md
```

不要期待新机器拥有权重或数据；本仓库明确没有上传这些大文件。恢复实验需要重新准备数据盘、BERT 权重和依赖，并按本交接文件检查绝对路径。先不要直接运行训练。
