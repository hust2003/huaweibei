# 持续目标与当前执行状态

更新时间：2026-11-15约22:35，北京时间。以各run.json/jobs.json为准。目标active，无预算上限；未完成，不自行暂停或结束。用户要的是高水平Multimedia Systems英文稿、必要实验和全部图表/复现材料，允许删减比赛内容；没有向外提交授权。禁止自行派生agents。

## 约束与入口

数据/结果/论文大资产在数据盘；data/result/weights/figures/tables为链接。终端命令用`scripts/step.sh`，监视`bash scripts/watch_experiments.sh`。学术加速未启用。shell因bwrap失败用require_escalated；未有自动审批拒绝。用户新给1773行建议已读完，对照`ADVICE_RECONCILIATION.md`；主方案`MULTIMEDIA_SYSTEMS_PUBLICATION_BLUEPRINT.md`。每约60秒给有意义中文进展；不要把预期趋势写成结果。

## 核心实测与取舍

旧large A0/A2/A3各3seed+127valid已完成，来源201552汇总。NLL/router收益弱且有clean混淆；同步TAV逐位置条件全零、方差恒定。旧large不能混入新共同base/回归主表。

新publication_v1基础TEXT/LF/P0各3seed训练和127条件评估已全部成功。完整审计来源`result/20261115_221336_529903_publication_v1_mosi_foundation_matched_summary`：重算261747预测行；前22共同epoch逐ID训练mask逐bit相同。

| 模型 | clean MAE | 扰动MAE | 扰动Nonzero Acc2 |
| --- | --- | --- | --- |
| LF | .7168±.0031 | .8318±.0038 | 82.808±.701% |
| P0 | .7174±.0101 | .8391±.0029 | 81.533±.712% |
| TEXT | .7312±.0029 | .8494±.0030 | 81.625±.227% |

当前复杂P0不胜简单LF，用户已明确知晓。保留负结果；不能继续预设七专家/NLL一定应保留。P0−LF扰动相对clean的额外Acc2差+.731±.283pp不抵消绝对分数落后。全部valid，不是test或SOTA。

## 活跃队列

- TFR3seed训练：`result/20261115_211652_421043_publication_v1_mosi_TFR_three_seed_stage`，session73717。1111/1112完成，1113运行。
- EMT3seed：`result/20261115_213800_075217_publication_v1_mosi_EMT_three_seed_stage`，session13030。1111完成(best15,cleanMAE.69293)，1112运行。不要用单seed排名。
- 上下文B0/B2/B3/BZ各3seed：`result/20261115_215326_243723_publication_v1_mosi_context_four_controls_three_seed_stage`，session8663。B01111完成(best17,cleanMAE.71663)，B21111运行，其余排队。
- EMOE3seed：`result/20261115_223035_266476_publication_v1_mosi_EMOE_three_seed_stage`，session12472。等待TFR外层成功后单并发，仍约3训练并发。
- 基础+TFR评估恢复：`result/20261115_220923_706461_publication_v1_mosi_foundation_TFR_evaluation_resumed`，session88420。
- EMT评估：`result/20261115_213935_770493_publication_v1_mosi_EMT_shared_evaluation_stage`，session47254。
- B家族评估：`result/20261115_222407_251825_publication_v1_mosi_context_shared_evaluation_stage`，session26780；B01111已成功。
- EMOE评估：`result/20261115_223115_181636_publication_v1_mosi_EMOE_shared_evaluation_stage`，session20700。
- B01111方差/路由127条件诊断：`result/20261115_223140_387183_publication_v1_mosi_B0_seed1111_uncertainty_diagnostics`，session39936，运行中。

## 实现与验证

固定共同协议`configs/publication_v1.json`：原BERT-base全部微调、40epoch上限/早停8、clean valid MAE选点、回归、clean/corrupt .35/1，实际逐轮mask trace。B家族说明`OBSERVED_CONTEXT_VERSION.md`：仅补充读取可观测时序latent的attention条件；B0=NLL+σ路由，B2=MSE无σ路由，B3=NLL无σ路由，BZ=同计算context乘0。真实BERTAMP/不可观测无泄漏/同步非恒定/strict重载验证成功214635/214915。只是结构能力，不能当误差排序或性能证明。

TFR和EMT适配验证均通过，文档`EXTERNAL_BASELINE_ADAPTERS.md`。不调用作者trainer/test逐轮评价，使用共同loader/masks/选点，原生目标和建议LR适配登记，不叫原论文分数复现。EMT允许专有optimizer_groups，其余默认不变。

EMOE新adapter `msa/external_emoe.py`，317295771参数，router196525227，保留原巨大router。成功检查`result/20261115_222930_771412_publication_EMOE_adapter_validation_batch_semantics`：原生loss逐式核对delta0，AMP BERT/router梯度，所有state bitwise重载，预测delta0，全缺失有限。batch1 vs2约3.185e-5，但固定batch形状改变其他样本当前输出delta0；二者区分清楚。前两失败保留（缺pynvml、过严batchsize数值阈值）。按作者requirements仅安装pynvml11.5.3到data/external/tools/python；没有改训练venv。源manifest兼容files/source_files，全部hash核验。

TFR曾完整127评估仅clean GPU replay固定atol失败；779state bitwise相同，最大1.168e-5、MAE差6.3e-8、binary sign翻转0。所有方法统一使用atol+rtol各1e-5，失败源保留，完整预测重审新run220814成功。不要随意继续改阈值。

`diagnose_routing_variance.py`已适配pub回归决策和dataset，保留旧head决策；新增availability粗分层shuffle和conditionmean，检验连续σ是否影响决策而非仅missing indicator。尚未启动该新诊断。`run_publication_evaluations.py`已加同dataset/protocol/去重检查及自动dataset/seed记录；evaluate也核对mask dataset，MOSI原计算不变。

## 资源和论文资产

约22:25 data32/50GiB，余19GiB；EMOE0更新验证已另占1.27GB，后续12B/外部和MOSEI会继续增加。不要删用户sum/比赛原始数据。XOR原BERT+zstd无损原型仅省约7.9%，未接主checkpoint。后续要实测容量并保留必要权重，不能悄悄有损保存。

`paper/manuscript_working.md`已有英文主体、参考架构公式和真实开发结果/范围，不是最终稿。Figure1真实mask示意已视觉核查。新基础曲线PNG/SVG/PDF与8类开发表/审计/英文caption归档`paper/{figures,tables}/development_foundation_*`，来源222835，manifest含hash和development标签，已视觉核查。不当最终test主表。

## 尚需工作

1. 继续监视训练/诊断，完成各3seed汇总；尤其B0对BZ、B2/B3、LF和外部，不预设正结果。补必要的参数匹配、3vs7、pf residual、静态/单位σ路由等对照，按实测决定保留组件。
2. 接入MulT强通用基线；HME原生test使用同batch其他样本(无测试标签证据)，须另设batch辅助协议或明确trainbank适配，不默默与独立样本主表混用。
3. 完整MOSEI/CH-SIMS仍未正式训练。MOSEI主规模证据、中文/非对齐须单独接口与冻结协议。test未模型评估。
4. 最终关键比较视方差扩5seed；多mask重复/async/wholemodality/OOD/固定错误失配、机制误差排序和连续方差决策价值、独占GPU效率还未齐。
5. 实验后冻结方法/协议再test，完成真实图表、英文稿和补充复现，不只提交计划或后台队列。

文献主来源和细节见blueprint/audit及data/external/papers EASE/TAME。高近邻已经存在probabilistic completion/uncertainty/expert fusion组合，不能声称其组合首创。HME等固定源码、QA-MoE候选仍非确认官方。无外部期刊提交授权。
