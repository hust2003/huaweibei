# MOSI验证集缺失与机制诊断

固定seed1111第17轮checkpoint，229条valid，127种条件。不是test结果或重训练式结构消融。

## 方差与误差（跨条件描述性汇总）

| 模态 | 位置数 | Spearman | 95%名义覆盖的实际覆盖 |
| --- | ---: | ---: | ---: |
| audio | 60288 | 0.5679 | 99.37% |
| text | 62928 | 0.4608 | 95.46% |
| vision | 59979 | 0.7859 | 97.98% |

覆盖率为各latent维度的边际覆盖，非整个向量同时覆盖。跨条件重复样本的汇总相关只作描述，不作独立样本显著性检验。

选中checkpoint时训练采样的名义最大缺失率为0.5000；策略为fixed_distribution_from_epoch_one，实际率以保存的mask及统计为准。

路由为样本级稠密七专家softmax，全部专家参与计算；本轮不作为延迟或FLOPs实测。

![缺失曲线](plots/robustness_curve.png)

![路由](plots/routing_50percent.png)

![方差分组](plots/variance_quantiles.png)
