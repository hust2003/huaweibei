# 固定B0的路由方差输入诊断

Only last three router input slots change; encoder, imputation mean, inputs, weights and labels remain fixed. One deterministic shuffle per condition, descriptive only. Not a retrained architecture ablation.

三个机制 × T/AV/TAV × 50%名义缺失；每条件一份预固定shuffle，只作描述。不是重训练消融或总体因果解释。

| 干预 | 专家权重平均绝对变化 | 回归平均绝对变化 | 类别改变比例 |
| --- | ---: | ---: | ---: |
| condition_mean | 0.000197 | 0.000061 | 0.000% |
| unit_missing_indicator | 0.000624 | 0.000186 | 0.000% |
| within_availability_bin_shuffle | 0.000159 | 0.000051 | 0.000% |
| within_condition_shuffle | 0.000246 | 0.000080 | 0.000% |
| zero | 0.000817 | 0.000252 | 0.000% |