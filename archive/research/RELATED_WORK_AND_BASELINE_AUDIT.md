# 相关工作与官方基线复核

核查日期：2026-11-15。本文只登记核验到的方法和代码状态，不把论文数值当实测结果。全局投稿设计及TFR-Net/EMT-DLFR等新增优先级见[投稿总方案](MULTIMEDIA_SYSTEMS_PUBLICATION_BLUEPRINT.md)。补充发现[QA-MoE候选仓库](https://github.com/U235-Aurora/QA-MoE)，自引对应论文，但作者来源及架构一致性仍须核查；不能直接标为官方完整实现。下表“尚未定位作者代码”记录的是首次核查状态。

## 当前定位需要收窄

不确定性、MoE、缺失补全及一致性学习均已有研究。论文不能只以这些组件共现作为创新依据。当前拟检验的具体问题是：**对人工遮挡且原本可观测的局部latent，以清洁latent为目标学习条件均值/方差，再将缺失位置方差汇总用于七个模态子集专家，这一信息是否有独立收益？** 同步TAV输入全零条件使方差退化，是必须保留并解决的现有缺口。

## 已核验的接近方法

| 方法 | 已核验内容 | 与当前实现比较时要问什么 |
| --- | --- | --- |
| MQA-MSA | 经验特征方差质量分级，重建/增强与层次融合；用户PDF已读 | 不同方差定义需要直接误差关联和同协议收益，而非换名称 |
| EUAR | 专家概率表示及不确定性路由约束；已有不确定性与MoE结合 | 当前latent补全目标、七个模态子集和局部缺失条件带来什么额外证据 |
| QA-MoE | 模态Gaussian表示、由方差导出的质量信号、专家聚合与最终回归NLL | 区分同模态概率表示/最终标签NLL与跨模态缺失latent监督，仍需公平实测 |
| U-MOE | 出版方预览明确结合跨模态随机预测密度、重建、不确定性和局部稀疏专家 | 该组合已存在；需进一步全文核验，不能仅声称“补全+不确定性+MoE”独有 |
| HME | NeurIPS官方论文及作者仓库已定位，面向缺失模态 | 比较其补全/增强条件、输入协议及完整与缺失性能 |

原始来源：

- MQA-MSA：用户`s00530-026-02705-z.pdf`，[出版方](https://doi.org/10.1007/s00530-026-02705-z)。
- EUAR：[原论文](https://doi.org/10.1145/3664647.3680949)，[公开仓库](https://github.com/ZixianGao/EUAR)自述仅partial implementation，不能假定完整官方复现。
- QA-MoE：[arXiv v2方法全文](https://arxiv.org/html/2604.05704v2)，[ACL论文](https://aclanthology.org/2026.acl-long.1461.pdf)。尚未从原文定位作者代码链接。
- U-MOE：[Pattern Recognition原始预览](https://www.sciencedirect.com/science/article/pii/S0031320326003821)，DOI 10.1016/j.patcog.2026.113417。当前可核验为预览，未据此声称已读完整实验细节或已获得源码。
- HME：[NeurIPS官方论文入口](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d079de28c5e3f22e3507db24e870126b-Abstract-Conference.html)，[作者仓库](https://github.com/YetZzzzzz/HME)。

## 已下载并固定的官方源码

源码位于数据盘`data/external/baselines/`。只做源码审阅，未执行第三方训练/安装脚本。

| 方法 | commit | 许可登记 | 实际复现状态 |
| --- | --- | --- | --- |
| MMIN | 69a45fedff66fa0da74205ad425440c1ee8f6d1f | MIT | master分支71个源码文件；原入口针对IEMOCAP/MSP，包含先训全模态编码器再训MMIN的两阶段协议。MOSI回归及局部掩码须适配并明确标注。 |
| SMIL | 0d0e827a31097650db7f6b487e2cccbeee39b29c | 仓库未提供明确license | 原作者链接重定向deep-real；存在缺失训练脚本，但所读脚本使用AV-MNIST、LeNet、metann及预训练路径。README的To-do不是“全部缺失代码不存在”的证据；当前没有跑通MOSI三模态协议。 |
| EMOE | c4759c748105e18354cd9082b1d8c6d310f1f9d8 | 仓库未提供明确license | 支持MOSI/MOSEI，默认config_regression.json不存在而config/config.json存在；文本封装默认BERT-base，原训练每轮计算test。接入时须固定配置路径、统一文本预算并封存test。 |

SMIL/EMOE许可状态如实登记，未将其源码并入待发表的自有方法；后续复现实验与可公开分发材料分别处理。

## 对实验矩阵的影响

1. A0/A2/A3同初始化三种子比较已完成，见[结果与决策](CORE_ABLATION_DECISION.md)。目前存在seed差异与指标权衡，不能据此宣称全面稳定收益。
2. 增补普通masked-pooling/late-fusion基线，判断复杂结构是否优于简单可复核模型。
3. 近期对比优先增加EMOE/HME及可获得实现的接近不确定性MoE方法；MMIN/SMIL适配要登记算法与数据协议差异。
4. 若只拿到论文、没有同协议代码，列文献背景或明确“按论文近似重实现”，不填写虚假的复现结果。
5. 已完成A0 seed1111在九组条件内打乱方差、置零及单位方差缺失标记的固定权重诊断；预测敏感性有限，见[实际结果](../result/20261115_200622_477487_mosi_A0_seed1111_router_variance_interventions/analysis.md)。此类推理诊断不代替A3重训。
6. 完整MOSEI和中文适配阶段须沿用冻结的比较协议；不能因valid单个数字较高就声称已超过文献test结果。
