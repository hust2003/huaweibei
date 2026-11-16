# MOSI验证集缺失与机制诊断

固定seed1113第11轮checkpoint，229条valid，127种条件。不是test结果或重训练式结构消融。

## 方差与误差（跨条件描述性汇总）

| 模态 | 位置数 | Spearman | 95%名义覆盖的实际覆盖 |
| --- | ---: | ---: | ---: |
| audio | 60288 | 0.7840 | 97.43% |
| text | 62928 | 0.1495 | 97.14% |
| vision | 59979 | 0.7143 | 96.40% |

覆盖率为各latent维度的边际覆盖，非整个向量同时覆盖。跨条件重复样本的汇总相关只作描述，不作独立样本显著性检验。

选中checkpoint的课程名义最大缺失率为0.2769；配置最终名义上限为0.5，额外独立块还可改变实际率。

路由为样本级稠密七专家softmax，全部专家参与计算；本轮不作为延迟或FLOPs实测。

![缺失曲线](plots/robustness_curve.png)

![路由](plots/routing_50percent.png)

![方差分组](plots/variance_quantiles.png)
