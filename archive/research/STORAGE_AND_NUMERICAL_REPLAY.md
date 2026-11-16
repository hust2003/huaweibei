# 存储与GPU重放的实测记录

2026-11-15。这里登记工程证据，不将其算作方法创新或性能收益。

## 无损存储原型

在保留原TEXT seed1111检查点的前提下，试验“原始BERT逐字节XOR差分+Zstandard”。原始439,321,501 bytes，压缩后404,648,085 bytes，仅节省7.89%，编码约11.3秒。所有状态逐张量bitwise相同，保存过程CPU RNG不变，实际预测差为零。

收益不足以支持改变当前队列格式，因此**不启用**。原型保留于[验证运行](../result/20261115_215907_574734_publication_lossless_checkpoint_storage_validation/codec_validation.json)，原模型未删除。已有冻结BERT引用格式与该原型是两种独立方案；publication_v1全量微调，没有可直接省略的冻结BERT参数。

约21:55数据盘使用29.35/50GiB。后续MOSEI和SIMS多基线可能触及容量，需要在进入大阶段前实际核算；不能无损假设压缩一定能解决。用户原始材料和重要训练checkpoint继续保留。不得为腾空间擅自删除原始sum或比赛数据。

## TFR训练后检查点重放

首次127条件评估在最终重放检查失败：最大绝对差1.168251e-5，略超固定1e-5阈值。完整条件预测已经保存，原失败run及日志保留。

随后逐张量检查训练后检查点：779个state tensor全部bitwise一致。预测二分类符号改变0条，clean MAE差约−6.27e-8。按统一FP32混合标准`abs(delta) <= 1e-5 + 1e-5*abs(reference)`，最大归一误差0.41184。

共同评价程序现显式记录绝对/相对容差、最大绝对/归一误差、符号改变数，并逐张量核对加载state。该标准适用于所有后续方法，而非根据某个方法的优劣单独改变规则。恢复时重算全部127组逐样本指标，核对mask和checkpoint哈希，不重训、不改变预测、不删除困难条件。新重审运行独立保存，注明复用完整预测的来源；原失败不改为成功。

证据：[原失败与诊断](../result/20261115_214913_805054_publication_v1_mosi_TFR_1111_fixed_valid/replay_diagnosis.json)、[完整预测重审](../result/20261115_220814_074929_publication_v1_mosi_TFR_1111_fixed_valid_reaudited/evaluation.json)。
