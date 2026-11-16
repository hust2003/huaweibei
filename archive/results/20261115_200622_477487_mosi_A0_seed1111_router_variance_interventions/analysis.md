# 固定A0的路由方差输入诊断

Only last three router input slots change; encoder, imputation mean, inputs, weights and labels remain fixed. One deterministic shuffle per condition, descriptive only. Not retrained ablation A3.

三个机制 × T/AV/TAV × 50%名义缺失；每条件一份预固定shuffle，只作描述。不是重训练消融或总体因果解释。

| 干预 | 专家权重平均绝对变化 | 回归平均绝对变化 | 三分类改变比例 |
| --- | ---: | ---: | ---: |
| unit_missing_indicator | 0.000040 | 0.000009 | 0.000% |
| within_condition_shuffle | 0.000121 | 0.000022 | 0.000% |
| zero | 0.001290 | 0.000286 | 0.000% |