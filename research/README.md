# 独立研究版本

2026-11-15：A0/A2/A3各三种子训练与九模型全部127组valid条件评估已完成。详见[核心消融报告](../result/20261115_201552_817075_mosi_A0_A2_A3_core_ablation_summary/core_ablation_report.md)、[实验决策](CORE_ABLATION_DECISION.md)及[现有可用权重](../result/20261115_201637_513299_available_weights_verified_catalog/available_weights.md)。A0完整组合的平均收益较小且存在seed差异，NLL呈现MAE/Acc-2权衡；test未评估。

本目录基于 `legacy_training/src/` 的模型、数据、缺失和损失实现建立副本。原始 legacy 文件不修改。

本轮只修正以下已审计问题，保留原七专家、预测头和联合损失框架：

- BERT attention 保留特殊词元；模态编码、池化、可用率和方差汇总使用独立 content_mask。
- 人工请求掩码与补全监督分开；监督限定为 `chosen & content & original_obs`。路由仍使用全部内容缺失位，包括自然缺失。
- 缺失位置数量取 floor，0% 对原输入严格不作改变。输出请求率、新增缺失率、最终缺失率。
- 固定评估扰动由样本 ID、mask_seed 和条件决定，与批次顺序、batch size 和训练 seed 无关。
- BERT 梯度检查点使用 `use_reentrant=False`，验证冻结 embeddings/前12层后高层仍有梯度。

`HighAccuracyMSA(cfg)` 默认从原始预训练文本模型加载。只有显式传入 `checkpoint_state` 才从配置建结构，且构造结束前严格加载全部参数。

`scripts/validate_research.py` 运行构造样本语义检查；其 token embedding 后端仅用于排错。

`scripts/pilot_research.py` 使用比赛 checkpoint 在比赛 train 上做工程 warmstart，检查完整 BERT 梯度和100次参数更新、显存与速度。它采用恒定学习率、最大缺失率0.2，不访问 valid/test，也不作为公开基准结果或修正版正式从头重训成绩。实际掩码逐样本保存在 `mask_trace.jsonl`。正式公开实验须另取原始预训练权重与标准公开数据，不使用比赛 checkpoint 初始化。

公开pilot使用互斥的`--pretrained-model`入口，从AutoDL公共原始BERT初始化；公开数据入口禁止传比赛checkpoint。MOSI实际音频/视觉维度为5/20，已由数据配置化适配。`scripts/train_mosi.py`已完成1111/1112/1113三种子A0，valid选择、test未评估；`scripts/diagnose_research.py`已完成seed1111的127组固定valid条件及不确定性/路由分析。

实测机制限制：同步TAV缺失时，其他两模态同位置条件均被置零，当前逐位置补全MLP给出常量方差，54条模态/条件的Spearman无定义。保留该负结果，不根据跨条件汇总正相关宣称所有模式下方差有效。上下文补全若进一步改结构，需新增独立版本并重训对比。

所有运行通过 `scripts/run_recorded.py` 写入 `result/` 独立目录；失败保留日志。源代码快照、数据与权重哈希、环境前后状态及命令均保存在每轮目录。
