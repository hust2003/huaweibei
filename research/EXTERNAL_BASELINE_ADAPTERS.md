# 外部基线共同协议适配记录

2026-11-15。官方模块来源、原生协议和本文受控适配分别登记；不把本机验证成绩冒充原论文复现数字。每次新配置读取会核对全部固定源码文件SHA-256。源码获取阶段的`executed=false`是获取时记录，后续仅实例化已审阅模块，不调用作者训练入口。

## TFR-Net

来源：`thuiar/TFR-Net`，commit `00f06a68a44a6b6fc0043f01954336f30ec3b090`，MIT。使用作者Alignment、Generator、Fusion与BERT接口对应结构。数据为共同aligned50特征；作者原研究包含非对齐序列，因此标为共同协议适配。

保留原生L1情感监督和模态加权SmoothL1重建（MOSI权重5/2/20）。作者默认combine分支引用未提供的weight_sim_loss，采用论文SmoothL1形式，不加入未明确配置的CMD。重建监督仅用人工且原有观测的内容位；GRU长度保留结构attention前缀，不能将首位false的content mask误当长度mask。共同clean/corrupt监督权重0.35/1，恢复从首轮起共同训练，此处与作者trainer的单缺失视图/恢复暖启动不同，结果不称原生协议复现。

第一验证候选采用作者推荐非文本LR0.002、文本LR1e-5；AdamW decay、scheduler、更新预算及valid选点采用共同框架。不同方法的学习率不强制等值，后续验证调参机会需对等记录，不能因统一LR导致基线欠拟合后宣布优越。

兼容修复不改变可训练结构：旧fairseq位置range缓存要在InferenceMode之外分配；epsilon注册为可随模型移动的buffer。预测-only路径仅运行一次BERT，与native输出严格比较，训练仍使用作者成对前向。source模型中的生成分支维度注意力行为保留；不额外宣称该分支在所有内部计算上与batch无关。实际预测已检查单样本/批次一致。

成功检查：[AMP与重载验证](../result/20261115_211412_303078_publication_TFR_adapter_validation_amp/checks.json)。包括原生/快路径预测相同、clean A/V目标不影响预测、batch差异在1e-5内、真实BERT/生成器/注意力梯度、AMP反向、全部保存状态逐张量bitwise相同。此前缓存错误和过严1e-6重载容差失败均保留；最终GPU绝对预测容差1e-5，实际约1e-6，不把浮点近似称为状态差异。

## EMT-DLFR

来源：`sunlicai/EMT-DLFR`，commit `e4216215565292360e9c3fc43c8cd6e127df19c2`，MIT。保留作者EMT融合、SimSiam projector/predictor、低层重建以及无界回归头。原生高层对称负cosine attraction与低层SmoothL1恢复按原权重组合，不附加本文NLL或路由损失。

aligned接口显式把音视频content压紧为前缀序列，并在文本中排除CLS后按内容长度提供mask；原自然缺失仍为零、不是恢复真值。修复作者LSTM和长度squeeze在batch1时丢批次维度的问题，并提供未使用的fusion_method构造字段。预测-only计算省略训练专用projector/reconstruction，已对native前向输出验证。

使用作者各组推荐LR/decay（MOSI文本5e-5、audio/other1e-3、video1e-4），但AdamW、warmup-cosine、40轮上限/早停8、train/valid划分和clean-MAE选点为共同框架；原生Adam和非对齐数据的论文结果单独看待。

成功检查：[EMT验证](../result/20261115_213410_496179_publication_EMT_DLFR_adapter_validation/checks.json)。预测与native相同、batch1一致、全模态缺失有限、每个参数被优化器覆盖一次、BERT/LSTM/恢复/projector AMP梯度均通过；重载所有state bitwise相同，预测差约2.8e-8。

初始三seed已排队，在基础队列结束后启动，避免扩大当前GPU并发。恢复类基线的收敛曲线、调参预算和独占效率仍须补全；适配验证不是性能验证。

## EMOE（适配验证中）

来源：`fuyyyyy/EMOE`，commit `c4759c748105e18354cd9082b1d8c6d310f1f9d8`。保留完整flatten路由器、三单模态专家、作者卷积/Transformer与融合头；不能为了节省资源悄悄缩小原生路由器。保留L1融合/单模态任务、负熵、基于单模态误差的stop-gradient路由目标、分布蒸馏。通道顺序为text/vision/audio。clean/corrupt成对应用原生损失；共同AdamW/调度/预算/选点替代原生Adam/plateau。首候选使用作者全部参数LR1e-4，后续调参机会需对等。

原生trainer包含逐轮test评估，本项目不调用；实例化模型时包导入会定义trainer类，但不会执行其训练方法。依赖`pynvml==11.5.3`按作者requirements安装在数据盘独立目录。首轮缺依赖失败保留；第二轮发现不同batch size的浮点差异约3.2e-5，进一步固定batch形状改变同批其他样本，以区分数值误差与语义上的跨样本依赖。正式训练须等验证结束。

## HME（协议差异审计，尚未训练）

来源：`YetZzzzzz/HME`，commit `cdb1d60b30bddb5ba7fe7762dadaf7e21dc8619f`。作者`HME_MSA/HME_model.py`中的`forward`和`test`都调用`get_similar_embeddings`，以同一批其他样本的相似表示或batch均值辅助当前样本；推理结果因batch组成而异。此行为使用输入特征，没有证据说明使用测试标签，不能称作标签泄漏。

独立样本推理的主协议不能默默与该batch辅助推理混用。可另设固定batch组成、明确输入访问范围的原生轨道；也可实现仅训练集记忆库的独立推理适配，但它改变了方法，必须单独标注并验证。尚未决定前，不填入主比较成绩。原生test DataLoader shuffle也须冻结；batch1 squeeze和VIB采样稳定性仍需核查。
