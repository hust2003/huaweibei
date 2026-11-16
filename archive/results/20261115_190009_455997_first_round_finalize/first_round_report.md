# 首轮真实实验结果

全部公开特征已获取、校验并放入数据盘；已完成历史复现、独立掩码修正、完整BERT梯度验证、MOSI三种子A0训练和固定缺失诊断。

## 数据与存储

| 数据集 | train / valid / test | 文件 | 状态 |
| --- | --- | --- | --- |
| MOSI | 1284 / 229 / 686 | data/public/mosi/aligned_50.pkl | 官方SHA-256及数据审计通过 |
| MOSEI | 16326 / 1871 / 4659 | data/public/mosei/aligned_50.pkl | 官方SHA-256及数据审计通过 |
| CH-SIMS | 1368 / 456 / 457 | data/public/ch_sims/unaligned_39.pkl | 官方SHA-256通过；共享来源视频的提供方划分已记录 |

实际数据目录：`/root/autodl-tmp/expp/data/`。实际结果目录：`/root/autodl-tmp/expp/result/`。工程内对应路径为软链接，原数据及比赛权重迁移前后逐文件哈希一致。

刚下载的BERT副本已按用户要求删除；当前使用AutoDL公共bert-large-uncased.zip，在数据盘解压并保留来源哈希。本轮未启用学术加速，未改动原有系统网络变量。

比赛3395/728/727条分别完整包含于公开MOSEI的train/valid/test对应划分；没有跨划分ID重叠。公开训练始终从原始预训练模型初始化，未用比赛checkpoint。

## MOSI A0：三个固定种子的验证结果

仅valid选择checkpoint；test尚未用于模型评估。二分类基于回归输出，Non0排除真实零标签并以>0为正；Has0保留零并以>=0为正。标准差采用ddof=1。

| seed | 最优epoch | 停止epoch | Acc2排除零 | MAE | Pearson |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1111 | 6 | 14 | 85.648% | 0.86566 | 0.77647 |
| 1112 | 11 | 19 | 89.352% | 0.72393 | 0.79833 |
| 1113 | 11 | 19 | 87.500% | 0.77340 | 0.77481 |

| 指标 | mean ± sample std |
| --- | --- |
| acc2_excluding_zero | 87.5000 ± 1.8519% |
| weighted_f1_binary_excluding_zero | 87.3541 ± 2.0053% |
| mae | 0.7877 ± 0.0719 |
| pearson | 0.7832 ± 0.0131 |

三份229行预测均独立复算通过。首个运行Non0原代码使用>=0，选中预测没有精确零值，按官方>0复算结果不变；checkpoint选择本身不依赖二分类指标。

## 固定缺失与机制诊断

固定seed1111模型、229条valid、127种条件。50%单块TAV缺失时Acc2排除零为68.519%，MAE=1.26830。这是输入扰动诊断，不是重训练消融。

发现重要限制：54条模态/条件诊断均来自同步TAV缺失，预测方差在这些条件的位置间恒定，Spearman无定义。其他模态同位置均不可观测时，当前逐位置补全MLP的条件输入被掩码置零，不能用该方差区分这些位置的相对补全难度。不能据 pooled 正相关宣称所有缺失机制下置信度有效。

下一步需先完成A2均值MSE/无方差路由与A3异方差NLL/无方差路由，再与A0比较。同步TAV的上下文补全若改结构，必须作为独立新版本验证，不覆盖本轮模型。

当前选中checkpoint可能早于课程最终缺失率0.5；已在诊断配置记录选中轮次的名义缺失上限。额外独立块也会改变实际缺失率。

[完整诊断与图表](../20261115_185111_669388_mosi_A0_seed1111_valid_diagnostics/analysis.md)

## 尚未完成

- A2/A3及其余重训练式结构消融、简单late-fusion和官方方法公平对比。
- 完整公开MOSEI训练；CH-SIMS中文骨干、非对齐时序及[-1,1]预测头适配。
- 冻结方案后的test最终评价、公开多数据集主表和SCI正文。

## 终端同步监视

```bash
cd /root/expp
bash scripts/watch_experiments.sh
```

后续执行命令经`scripts/step.sh`显示并记录到`result/execution_steps.log`。本报告只记录实际完成的本轮工作。
