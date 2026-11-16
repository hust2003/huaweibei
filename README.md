# SCI 转化：阅读、审计与 AutoDL 准备包

最新完整目标：形成Multimedia Systems英文稿、必要实验、图表和复现材料。见[投稿总方案](research/MULTIMEDIA_SYSTEMS_PUBLICATION_BLUEPRINT.md)及[共同骨干协议v1](research/PUBLICATION_PROTOCOL_V1.md)。已启动TEXT/LF/P0各三种子MOSI队列；源自本地AutoDL BERT-base，test继续封存。以下九个large模型为此前开发证据，不混入base新队列的主表。

2026-11-15 20:17 更新：A0/A2/A3各三种子训练及全部九模型的127组固定valid评估已完成，261,747行预测复算通过。见[核心消融报告](result/20261115_201552_817075_mosi_A0_A2_A3_core_ablation_summary/core_ablation_report.md)与[结果解读和下一阶段](research/CORE_ABLATION_DECISION.md)。当前结果存在指标权衡和seed差异，不宣称组件稳定全面提升。

**不需要重新上传权重。** 原始AutoDL BERT、完整比赛seed1111、九个新训练MOSI checkpoint均可用，11个文件已核对SHA-256，实际均在数据盘。见[可用权重清单](result/20261115_201637_513299_available_weights_verified_catalog/available_weights.md)。sum只作为背景材料，不依赖其中的不完整权重副本。

2026-11-15 远程首轮已完成：历史单模型复现、独立掩码/梯度修正、MOSI三种子A0训练、127组验证缺失及方差/路由诊断；MOSI、完整MOSEI、CH-SIMS已下载并校验。完整结果见 [首轮报告](result/20261115_190009_455997_first_round_finalize/first_round_report.md) 和 [运行索引](result/README.md)。公开test尚未用于模型评估。

在SSH终端运行 `bash scripts/watch_experiments.sh` 可每3秒查看实际命令、运行状态和日志。后续实际命令经 `bash scripts/step.sh <命令与参数>` 展示并保存到 `result/execution_steps.log`。

`data/`、`legacy_inference/weights/`、`result/` 为软链接，实际文件都在 `/root/autodl-tmp/expp/` 数据盘。后续下载强制落在数据盘；BERT使用AutoDL公共资源，刚下载的冗余副本已删除。学术加速仅在确有需要时临时对下载进程启用，结束关闭；本轮未启用。

独立修正版见 [research/README.md](research/README.md)。以下为准备包原始说明，历史 `results/` 路径已停用。新运行一律用 `scripts/run_recorded.py` 归档到 `result/` 独立目录；`bash run_preflight.sh` 已接入归档，使用项目内 `.venv/bin/python`。原 `legacy_*` 代码、数据和权重保留。

## 以下为上传前准备包的历史说明

下文保留初始整理记录，其中“尚未训练/下载/验证”的状态已由顶部最新进展替代。当前实验计划以[SCI执行计划](research/SCI_EXECUTION_PLAN.md)为准。

整理日期：2026-11-15。历史项目审计见 [项目审计](audit/PROJECT_REVIEW.md) 与 [原实验设计](audit/EXPERIMENT_PLAN.md)。

## 当前准备了什么

| 目录 | 内容 |
| --- | --- |
| `legacy_training/` | 原训练代码 `src/q1/q2/q3/configs` 和依赖说明，按原样保存 |
| `legacy_inference/` | 原离线推理代码、BERT 配置和 tokenizer，以及 seed 1111 的 `best_joint.pt` |
| `legacy_artifacts/` | 原验证集预测与指标、附件3/4预测、问题1对齐与问题3解释证据 |
| `data/competition_aligned_50.pkl` | 用户补充的完整比赛数据：3395/728/727 条，约994 MB |
| `data/competition_label.xlsx` | 同目录原标签表 |
| `data/aligned_50_sample.pkl` | 工作区 ZIP 中的样例：573/123/123 条；仅用于流程检查 |
| `data/attachment3_aligned/`、`data/attachment4_aligned/` | 30 条缺失样本和20条解释样本 |
| `data/competition_source.zip` | 工作区原始比赛数据压缩包，保留原视频及未对齐样例等材料 |
| `references/` | 原报告 PDF/DOCX、交接文档、MQA-MSA 和 SHARPEN-CAM 论文 |
| `audit/` | 代码审计、数据统计、9 个检查点元数据、原目录清单、PDF 文本与核验页面 |
| `scripts/` | 材料整理、CPU数据预检、离线单模型验证和传输校验脚本 |

**当前包用于第一轮预检，只复制1个联合检查点。** 另外8个历史检查点仍在原工程，已检查其元数据，详见 `audit/checkpoint_metadata.json` 的 `staged` 字段。若要完整复现原三种子分类/回归集成，应在原 Windows 工作区运行 `python expp/scripts/prepare_bundle.py --all-checkpoints`，补齐所有检查点后重建传输清单。现有 `legacy_inference/ensemble.json` 为原始配置，当前轻量包不能直接运行其中的完整集成。

完整比赛数据来源：`D:\2026华为杯\E题\E题数据\附件2-数据集特征文件\aligned_50.pkl`。原目录中的约2.90 GB未对齐完整版未复制，当前方法使用对齐输入。原文件均保留。

## AutoDL 上的第一轮检查

将整个 `expp` 文件夹传到服务器，进入它所在目录。以下命令以 `expp` 为工作目录，不依赖 Windows 盘符：

```bash
cd /你的上传路径/expp
python scripts/write_manifest.py --verify
python scripts/preflight.py --require-competition-full
```

数据预检只需 NumPy。GPU 推理环境优先按报告记录建立：Python 3.10/3.11、PyTorch 2.6.0（报告为 CUDA 12.4 构建）、Transformers 4.47.1。`requirements-autodl.txt` 固定了报告明确提供的三个 Python 包版本，其余包为兼容范围；它不是原训练环境的完整锁文件，尚未在 AutoDL 安装验证。

```bash
python -m pip install -r requirements-autodl.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
bash run_preflight.sh
```

`run_preflight.sh` 只做完整比赛数据预检和8条验证样本前向推理，不训练、不拟合阈值。显存不足可将评估命令的 `--batch-size` 降到1；CPU检查可改 `--device cpu`，速度会较慢。

完整单模型验证命令：

```bash
python scripts/evaluate_legacy.py --device cuda
```

输出在 `results/legacy_single_validation/`。它是未做跨种子集成与校正的单模型结果，不能与最终集成66.90%直接混用。seed 1111 joint 检查点保存于第8轮，其元数据 Accuracy 为64.9725%、MAE为0.6183947；仍需实际前向推理确认。

## 下一轮尚未准备完成的部分

1. 修正掩码和补全监督的独立研究版本及对应运行验证；原代码未改。
2. MOSI、完整公开 MOSEI、CH-SIMS 数据及统一接口，获取入口见 `audit/PUBLIC_DATASETS.md`；公开数据文件尚未下载。
3. 从头训练需要的原始 BERT 预训练权重。包内 tokenizer/config 不包含原始预训练参数；比赛检查点包含已经微调过的 BERT。不得把后者作为公开基准的默认预训练初始化。
4. MQA-MSA、MMIN、SMIL、EMOE 等统一条件下的复现实现、结构消融和不确定性验证。

本轮没有启动大规模实验，没有生成新的性能结论。今后训练输出应写到新的 `results/` 子目录，避免覆盖历史检查点。
