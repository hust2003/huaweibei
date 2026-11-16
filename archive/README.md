# huaweibei 研究归档

本目录保存本轮所有可见 user/assistant 对话、代码、研究文档和非权重结果。

- `conversation/ALL_VISIBLE_DIALOGUE_HISTORY.md`：完整可读对话，逐条按时间保存。
- `results/`：所有已生成的非 `.pt` 结果、CSV、JSON、日志、图表、固定掩码和审计文件。
- `research/`、`scripts/`、`legacy_*`、`audit/`、`paper/`：代码、配置、方案、工作稿和图表材料。
- `external_sources/`：外部基线文本源码及 provenance，不含第三方权重和数据。
- `ARCHIVE_MANIFEST.json`：归档文件 SHA-256 清单。

MOSI 11种方法/消融×3种子和127个验证条件已完整审计。MOSEI LF/P0/B0/EMT各3种子训练、接口和固定验证掩码已完成，但统一缺失评估因用户额度限制中断；部分结果保留，未完成评估不得当作完整结果。test从未用于本轮开发结论。

权重、预训练模型、原始数据集、缓存及大型二进制均未上传，仍在 AutoDL 数据盘。
