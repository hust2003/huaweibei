# 远程实验记录

新运行均保存在各自目录；原始 legacy 文件、数据和权重保留。时间均为北京时间。
**现有可用权重：**[11份已核验文件，无需重新上传](20261115_201637_513299_available_weights_verified_catalog/available_weights.md)。

**核心消融已完成：**[A0/A2/A3九模型、127组valid条件及配对三种子汇总](20261115_201552_817075_mosi_A0_A2_A3_core_ablation_summary/core_ablation_report.md)。存在指标权衡和seed差异，test未评估。

**最新首轮报告：[20261115_190009_455997_first_round_finalize](20261115_190009_455997_first_round_finalize/first_round_report.md)**，含三种子统计、数据盘位置和同步TAV方差退化限制。


## 已完成的首轮验证

- 原始传输清单248个文件校验通过；完整比赛数据3395/728/727，划分间无样本ID及来源视频重叠。
- 历史权重8条GPU前向通过；完整728条valid单模型复现通过，五项指标与checkpoint记录的最大差异小于1e-7。
- 独立研究版本15项构造语义检查通过；首次包导入失败及修复后重跑均保留。
- 完整BERT梯度审计通过，冻结embeddings与前12层，后12层及补全/方差/路由分支有非零梯度。
- 修正版100次成功参数更新完成，实际掩码与保存checkpoint已复核。此为比赛checkpoint工程warmstart，不能作为公开基准或正式修正版重训结果。

| 数据 / 评价对象 | n | Accuracy | Macro-F1 | MAE | Pearson |
| --- | ---: | ---: | ---: | ---: | ---: |
| 比赛valid / 单模型未校正 | 728 | 64.9725% | 62.5325% | 0.6183948 | 0.7130809 |

历史比赛复现只有seed1111，不计算其三种子mean±std；公开MOSI模型另列。

## competition_full pipeline pilot实测

- 评价对象：competition_warmstart_engineering_only。
- 成功更新 100 次，尝试 103 次；AMP溢出跳过的尝试未计入成功更新。
- batch=8，累积=4，训练样本处理次数=3296，仅访问train。
- 训练循环耗时 58.97 秒，稳定更新平均 0.5616 秒/次。
- 峰值GPU已分配显存 3.688 GiB；参数 346,245,375，可训练参数 163,307,775。
- 同条件40轮训练循环估计 0.668 小时，不含验证、checkpoint I/O，也不是全程训练实测。

## mosi pipeline pilot实测

- 评价对象：public_original_pretrained_pipeline_pilot。
- 成功更新 100 次，尝试 105 次；AMP溢出跳过的尝试未计入成功更新。
- batch=8，累积=4，训练样本处理次数=3352，仅访问train。
- 训练循环耗时 67.59 秒，稳定更新平均 0.6253 秒/次。
- 峰值GPU已分配显存 3.689 GiB；参数 346,223,703，可训练参数 163,286,103。
- 同条件40轮训练循环估计 0.285 小时，不含验证、checkpoint I/O，也不是全程训练实测。

## 存储与公开数据

工程中的data、legacy_inference/weights、result均为数据盘链接，实际位置是/root/autodl-tmp/expp/内对应目录。系统盘只保留代码、环境和小型材料。

用户要求删除的新下载BERT副本已经删除。当前原始BERT由/root/autodl-pub/BERT-Pretrain-Model/bert-large-uncased.zip解压至数据盘，未重新下载模型。

后续公开特征下载强制检查目标必须解析到/root/autodl-tmp，并显示每5秒速度、平均速度、ETA和可恢复分块。学术加速尚未启用；原有系统网络变量未改动。

- MOSI：已获取并通过维护者SHA-256校验；[来源记录](20261115_181813_571089_acquire_standard_mosi/provenance.json)。
- CH-SIMS：已获取并通过维护者SHA-256校验；[来源记录](20261115_183206_795847_acquire_ch_sims_data_disk/provenance.json)。
- MOSEI：已获取并通过维护者SHA-256校验；[来源记录](20261115_183210_059017_acquire_standard_mosei_data_disk/provenance.json)。
- mosi 审计：public_data_audit_passed；划分样本量 1284/229/686；[审计结果](20261115_182456_952079_mosi_data_audit/data_audit.json)。
- ch_sims 审计：requires_review；划分样本量 1368/456/457；[审计结果](20261115_184210_277928_ch_sims_data_audit/data_audit.json)。
- ch_sims 审计：public_data_audit_passed_with_protocol_notes；划分样本量 1368/456/457；[审计结果](20261115_184519_595577_ch_sims_protocol_review/data_audit.json)。
- mosei 审计：public_data_audit_passed；划分样本量 16326/1871/4659；[审计结果](20261115_185229_322414_mosei_full_data_audit/data_audit.json)。

## MOSI完整训练的验证选择结果

每行对应一次训练，按valid选点；test未评价。匹配三种子汇总见顶部核心消融报告。

| 模型 | seed | 最优epoch | Acc2排除零 | MAE | Pearson |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 1111 | 6 | 85.648% | 0.86566 | 0.77647 |
| A0 | 1112 | 11 | 89.352% | 0.72393 | 0.79833 |
| A0 | 1113 | 11 | 87.500% | 0.77340 | 0.77481 |
| A3 | 1111 | 9 | 86.574% | 0.76063 | 0.77912 |
| A2 | 1111 | 7 | 88.426% | 0.77500 | 0.76745 |
| A2 | 1112 | 7 | 87.037% | 0.84394 | 0.77211 |
| A3 | 1112 | 10 | 87.963% | 0.79371 | 0.76746 |
| A2 | 1113 | 5 | 87.037% | 0.81902 | 0.77098 |
| A3 | 1113 | 10 | 83.796% | 0.79160 | 0.77123 |

## 梯度检查点诊断

当前环境实测：原legacy默认梯度检查点在冻结embeddings/前12层时，后12层虽requires_grad=True也无梯度；任务头有梯度。独立版本use_reentrant=False已通过完整BERT梯度及实际参数更新检查。此结果仅代表当前环境，不据此推断旧环境历史训练。

## 运行索引

| 运行目录 | 状态 | 用途 |
| --- | --- | --- |
| [20261115_180625_882940_environment_create](20261115_180625_882940_environment_create/summary.md) | succeeded | engineering_check |
| [20261115_180638_561734_transfer_verify](20261115_180638_561734_transfer_verify/summary.md) | succeeded | engineering_check |
| [20261115_180641_991048_data_preflight](20261115_180641_991048_data_preflight/summary.md) | succeeded | engineering_check |
| [20261115_180656_153330_environment_dependencies](20261115_180656_153330_environment_dependencies/summary.md) | succeeded | engineering_check |
| [20261115_180809_262172_legacy_forward_smoke_seed1111](20261115_180809_262172_legacy_forward_smoke_seed1111/summary.md) | succeeded | single_checkpoint_smoke |
| [20261115_180922_283407_legacy_valid_full_seed1111](20261115_180922_283407_legacy_valid_full_seed1111/summary.md) | succeeded | single_checkpoint_uncalibrated |
| [20261115_181040_833724_research_semantic_checks_seed1111](20261115_181040_833724_research_semantic_checks_seed1111/summary.md) | failed | constructed_semantic_checks |
| [20261115_181120_689860_research_semantic_checks_seed1111](20261115_181120_689860_research_semantic_checks_seed1111/summary.md) | succeeded | constructed_semantic_checks |
| [20261115_181316_740716_research_pilot_100updates_seed1111](20261115_181316_740716_research_pilot_100updates_seed1111/summary.md) | succeeded | competition_warmstart_engineering_only |
| [20261115_181555_074850_public_sources_probe](20261115_181555_074850_public_sources_probe/summary.md) | succeeded | public_resource_availability |
| [20261115_181809_029310_acquire_original_bert_large](20261115_181809_029310_acquire_original_bert_large/summary.md) | succeeded | original_pretrained_weight_acquisition |
| [20261115_181813_571089_acquire_standard_mosi](20261115_181813_571089_acquire_standard_mosi/summary.md) | succeeded | public_dataset_acquisition |
| [20261115_182249_791432_legacy_gradient_diagnostic](20261115_182249_791432_legacy_gradient_diagnostic/summary.md) | succeeded | legacy_gradient_flow_no_updates |
| [20261115_182456_952079_mosi_data_audit](20261115_182456_952079_mosi_data_audit/summary.md) | succeeded | public_standard_split_audit |
| [20261115_182546_369995_mosi_original_pretrained_pilot_100updates_seed1111](20261115_182546_369995_mosi_original_pretrained_pilot_100updates_seed1111/summary.md) | interrupted | public_original_pretrained_pipeline_pilot |
| [20261115_182820_022440_data_disk_storage_setup](20261115_182820_022440_data_disk_storage_setup/summary.md) | succeeded | storage_migration |
| [20261115_183206_795847_acquire_ch_sims_data_disk](20261115_183206_795847_acquire_ch_sims_data_disk/summary.md) | succeeded | public_dataset_acquisition |
| [20261115_183210_059017_acquire_standard_mosei_data_disk](20261115_183210_059017_acquire_standard_mosei_data_disk/summary.md) | succeeded | public_dataset_acquisition |
| [20261115_183257_187031_mosi_autodl_bert_pilot_100updates_seed1111](20261115_183257_187031_mosi_autodl_bert_pilot_100updates_seed1111/summary.md) | succeeded | public_original_pretrained_pipeline_pilot |
| [20261115_183818_635299_mosi_A0_full_seed1111](20261115_183818_635299_mosi_A0_full_seed1111/summary.md) | succeeded | single_model_original_pretrained_validation_selected |
| [20261115_184210_277928_ch_sims_data_audit](20261115_184210_277928_ch_sims_data_audit/summary.md) | failed | public_standard_split_audit |
| [20261115_184327_815531_mosi_valid_fixed_masks](20261115_184327_815531_mosi_valid_fixed_masks/summary.md) | succeeded | shared_validation_missingness_protocol |
| [20261115_184519_595577_ch_sims_protocol_review](20261115_184519_595577_ch_sims_protocol_review/summary.md) | succeeded | public_standard_split_protocol_review |
| [20261115_184644_705250_mosi_A0_full_seed1112](20261115_184644_705250_mosi_A0_full_seed1112/summary.md) | succeeded | single_model_original_pretrained_validation_selected |
| [20261115_184651_418114_mosi_A0_full_seed1113](20261115_184651_418114_mosi_A0_full_seed1113/summary.md) | succeeded | single_model_original_pretrained_validation_selected |
| [20261115_185111_669388_mosi_A0_seed1111_valid_diagnostics](20261115_185111_669388_mosi_A0_seed1111_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_185229_322414_mosei_full_data_audit](20261115_185229_322414_mosei_full_data_audit/summary.md) | succeeded | public_standard_split_audit |
| [20261115_185330_544556_competition_public_mosei_overlap](20261115_185330_544556_competition_public_mosei_overlap/summary.md) | succeeded | source_dataset_overlap_audit |
| [20261115_190009_455997_first_round_finalize](20261115_190009_455997_first_round_finalize/summary.md) | succeeded | verified_results_and_three_seed_summary |
| [20261115_193801_586384_sum_materials_background_audit](20261115_193801_586384_sum_materials_background_audit/summary.md) | succeeded | source_material_and_research_scope_audit |
| [20261115_194235_673731_ablation_controls_and_compact_checkpoint](20261115_194235_673731_ablation_controls_and_compact_checkpoint/summary.md) | failed | paired_ablation_semantics_and_checkpoint_integrity |
| [20261115_194732_054326_ablation_controls_and_compact_checkpoint](20261115_194732_054326_ablation_controls_and_compact_checkpoint/summary.md) | succeeded | paired_ablation_semantics_and_checkpoint_integrity |
| [20261115_194850_417637_mosi_A2_A3_three_seed_stage](20261115_194850_417637_mosi_A2_A3_three_seed_stage/summary.md) | succeeded | paired_retraining_stage |
| [20261115_194854_470352_mosi_A3_full_seed1111](20261115_194854_470352_mosi_A3_full_seed1111/summary.md) | succeeded | retrained_ablation_validation_selected |
| [20261115_194854_471948_mosi_A2_full_seed1111](20261115_194854_471948_mosi_A2_full_seed1111/summary.md) | succeeded | retrained_ablation_validation_selected |
| [20261115_195014_076997_official_baseline_source_review](20261115_195014_076997_official_baseline_source_review/summary.md) | succeeded | pinned_official_source_preparation |
| [20261115_195502_429309_mosi_A2_full_seed1112](20261115_195502_429309_mosi_A2_full_seed1112/summary.md) | succeeded | retrained_ablation_validation_selected |
| [20261115_195556_114096_mosi_A3_full_seed1112](20261115_195556_114096_mosi_A3_full_seed1112/summary.md) | succeeded | retrained_ablation_validation_selected |
| [20261115_195653_964545_mosi_A2_seed1111_valid_diagnostics](20261115_195653_964545_mosi_A2_seed1111_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_195851_089374_mosi_A0_A2_A3_shared_mask_evaluation_stage](20261115_195851_089374_mosi_A0_A2_A3_shared_mask_evaluation_stage/summary.md) | succeeded | paired_validation_missingness_stage |
| [20261115_195854_592077_mosi_A0_seed1112_valid_diagnostics](20261115_195854_592077_mosi_A0_seed1112_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_200107_215213_mosi_A0_seed1113_valid_diagnostics](20261115_200107_215213_mosi_A0_seed1113_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_200217_358782_mosi_A2_full_seed1113](20261115_200217_358782_mosi_A2_full_seed1113/summary.md) | succeeded | retrained_ablation_validation_selected |
| [20261115_200318_426591_mosi_A2_seed1112_valid_diagnostics](20261115_200318_426591_mosi_A2_seed1112_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_200505_237057_mosi_A3_full_seed1113](20261115_200505_237057_mosi_A3_full_seed1113/summary.md) | succeeded | retrained_ablation_validation_selected |
| [20261115_200531_111927_mosi_A3_seed1111_valid_diagnostics](20261115_200531_111927_mosi_A3_seed1111_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_200622_477487_mosi_A0_seed1111_router_variance_interventions](20261115_200622_477487_mosi_A0_seed1111_router_variance_interventions/summary.md) | succeeded | fixed_model_router_variance_intervention |
| [20261115_200800_728422_mosi_A3_seed1112_valid_diagnostics](20261115_200800_728422_mosi_A3_seed1112_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_200953_923405_mosi_A2_seed1113_valid_diagnostics](20261115_200953_923405_mosi_A2_seed1113_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_201355_934836_mosi_A3_seed1113_valid_diagnostics](20261115_201355_934836_mosi_A3_seed1113_valid_diagnostics/summary.md) | succeeded | fixed_checkpoint_missingness_and_uncertainty_diagnostics |
| [20261115_201552_817075_mosi_A0_A2_A3_core_ablation_summary](20261115_201552_817075_mosi_A0_A2_A3_core_ablation_summary/summary.md) | succeeded | paired_three_seed_validation_analysis |
| [20261115_201637_513299_available_weights_verified_catalog](20261115_201637_513299_available_weights_verified_catalog/summary.md) | succeeded | existing_model_artifact_inventory |

## 复现与结果边界

环境：项目`.venv`复用AutoDL CUDA PyTorch 2.8.0+cu128，Python3.12.3；推理依赖固定见`requirements-experiment.txt`。与原报告的PyTorch2.6不同，历史推理已实测数值一致。

早期run.json的packages字典遇到系统与虚拟环境同名包会被系统版本覆盖。已修复归档器；对应历史运行增加environment_resolution_note.json，实际NumPy导入版本为1.26.4。原始run.json保留。

每轮包含命令、日志、开始结束时间、退出码、环境、源代码快照/哈希、数据/权重哈希及实际产物。summary.csv是所有运行索引；metrics_by_seed.csv仅含历史完整验证指标；pilot_summary.csv仅含pipeline测量；public_validation_by_seed.csv仅含实际完成的公开数据验证结果。

公开实验持续采用标准划分审计、原始预训练初始化、统一评估掩码和三种子训练。全部超参数与checkpoint选择仅使用train/valid；test用于冻结方案的最终评价。
