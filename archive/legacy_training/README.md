# 华为杯E题 - 多模态情感预测 - 精简版附件说明

精简版约 51MB，**不含** `.pt` 模型权重，**含**训练与推理源码。

**完整版（推理代码 + 权重，约 12GB）百度网盘：**

- 链接：https://pan.baidu.com/s/15cW9VHoEhEVF6DPiRfrewQ?pwd=yqb9
- 提取码：`yqb9`
- 分享名称：华为杯E题_完整版附件

评委复现问题2/问题3请下载该网盘包，按包内 `说明.md` 运行。同内容也写在本目录 `网盘完整版.txt`。

---

## 目录结构（与磁盘一致）

```
华为杯E题_精简版附件/
├── README.md
├── 网盘完整版.txt                                 百度网盘链接与提取码
├── attachment_manifest.json
├── 模型权重文件说明.txt
├── 代码/                                          训练 + 推理源码（无权重）
│   ├── src/  q1/  q2/  q3/  configs/  MSA-FET/
│   ├── requirements.txt
│   └── requirements-q1.txt
│
├── 问题1_特征提取与对齐/
│   ├── q1_figure_bundle.zip                      约24.3MB，对齐证据包
│   ├── 特征文件/
│   │   └── features_word_aligned_50.pkl          约18.5MB，100条词级对齐特征
│   ├── 对齐结果/
│   │   └── alignments.tar.gz                     约65KB，100个词级对齐 JSON
│   └── 统计报告/
│       ├── feature_summary_100.csv
│       ├── feature_summary_wide_100.csv
│       ├── alignment_audit_100.csv
│       ├── attachment1_manifest.csv
│       └── error.csv
│
├── 问题2_鲁棒性预测/
│   ├── 预测结果/
│   │   └── attachment3_predictions.csv           附件3共30条预测
│   ├── 性能评估/
│   │   ├── validation_ensemble_metrics.json
│   │   └── validation_ensemble_predictions.csv
│   └── 模型配置/
│       ├── ensemble.json
│       └── seed_1111|1112|1113/config.json
│
└── 问题3_可解释性预测/
    ├── q3_explainability_evidence.zip            约5.7MB，可解释证据包
    ├── 预测结果/
    │   ├── attachment4_predictions.csv
    │   └── attachment4_predictions_and_explanations.csv
    └── 重要性数组/
        └── {01..20}_{text,audio,vision}.npy      共60个文件
```

当前包内**没有**：`可视化/` 图片、`技术文档与报告/`、任何 `.pt` 权重。

---

## 代码（训练 / 推理）

工作目录是 `代码/`。先装依赖：

```bash
cd 代码
pip install -r requirements.txt
# 问题1特征提取另需: pip install -r requirements-q1.txt
```

问题2训练（3 seed 集成，权重写到本机 `result/result2`，不打进本精简包）：

```bash
python q2/train_ensemble.py --data /path/to/附件2_aligned_50.pkl --config configs/high_accuracy.json
python q2/infer_attachment3.py --folder /path/to/附件3pkl目录 --ensemble result/result2/ensemble.json
```

问题3：

```bash
python q3/train_clean_teacher.py --data /path/to/附件2_aligned_50.pkl --config configs/q3_clean_teacher.json
python q3/infer_and_explain.py --folder /path/to/附件4pkl目录 --ensemble result/result2/ensemble.json --video-dir /path/to/附件4视频
```

问题3正式推理使用与问题2同一套 `result/result2` 集成检查点。权重从网盘完整包拷入，或自行训练生成。

问题1入口：`python q1/run_q1.py ...`，词级强制对齐见 `q1/run_q1_forced_alignment.py`。OpenFace / OpenSMILE / BERT 需本机另装。

---

## 问题1

### `features_word_aligned_50.pkl`

100 条附件1样本，统一长度 50。用 `pickle.load` 得到的键与形状：

```text
text        (100, 50, 768)
audio       (100, 50,  25)
vision      (100, 50, 171)
word_mask   (100, 50)
audio_mask  (100, 50)
vision_mask (100, 50)
labels      (100,)
sample_ids  (100,)
metadata    长度 100 的 list[dict]
```

文本为 BERT-base 768 维；音频/视觉为词级重组后的序列特征（25 / 171 维），不是 OpenSMILE 74 维或 OpenFace 35 维那套官方附件2接口。

### `q1_figure_bundle.zip`

对齐证据压缩包，内含验证过的样本视频、转写、OpenFace 原始 CSV 等。解压后看包内 `bundle_validation_report.json`。

### `alignments.tar.gz`

100 个词级对齐 JSON。

### 统计报告 CSV

覆盖、对齐审计、样本清单。`error.csv` 可能为空或仅占位，以文件内容为准。

---

## 问题2

### `attachment3_predictions.csv`

30 行。列名是：

`id, pred_class, pred_label, pred_regression, p_negative, p_neutral, p_positive, missing_*`

不是 `sample_id / predicted_polarity / predicted_intensity`。极性看 `pred_label`，强度看 `pred_regression`。

### 性能评估与配置

- `validation_ensemble_metrics.json`、`validation_ensemble_predictions.csv`：验证集集成结果  
- `ensemble.json`：分类/回归集成权重  
- `seed_*/config.json`：三个 seed 的训练配置  

权重 `.pt` 不在本包。下载见文首百度网盘，或 `网盘完整版.txt`。

完整版每个 seed 三个检查点，单个约 1.3GB，九个合计约 12GB。

---

## 问题3

### `attachment4_predictions_and_explanations.csv`

20 条。含预测、`shapley_*`、`contribution_*`、`main_modality`、关键位置/近似时间、`key_text_tokens`、`keyframe_path`。

`keyframe_path` 写的是原工程相对路径（如 `result/result3/keyframes/01.jpg`）。本精简包未单独放这些 jpg；关键帧在 `q3_explainability_evidence.zip` 里。

### `q3_explainability_evidence.zip`

可解释证据包。内含 text-dominant（id=11）与 vision-dominant（id=19）案例：输入 pkl、原视频、真实解码关键帧、importance、PTS、校验报告。

### 重要性数组

`问题3_可解释性预测/重要性数组/{id}_{text,audio,vision}.npy`，id 为 `01`–`20`。

---

## 使用示例

```python
import pickle
import numpy as np
import pandas as pd

with open('问题1_特征提取与对齐/特征文件/features_word_aligned_50.pkl', 'rb') as f:
    data = pickle.load(f)
print(data['text'].shape, data['audio'].shape, data['vision'].shape)

q2 = pd.read_csv('问题2_鲁棒性预测/预测结果/attachment3_predictions.csv')
print(q2[['id', 'pred_label', 'pred_regression']].head())

q3 = pd.read_csv('问题3_可解释性预测/预测结果/attachment4_predictions_and_explanations.csv')
print(q3[['id', 'main_modality', 'contribution_text', 'contribution_audio', 'contribution_vision']].head())

text_imp = np.load('问题3_可解释性预测/重要性数组/01_text.npy')
print(np.argsort(text_imp)[::-1][:5])
```

---

## 模型（供对照，权重在完整版）

- 文本骨干：`google-bert/bert-large-uncased`（推理/训练）
- 主网络：`HighAccuracyMSA`，3 seed（1111/1112/1113）集成
- 问题1特征提取另用 BERT-base、OpenFace、OpenSMILE，以及对齐用 Wav2Vec2；本 pkl 里 audio/vision 维数以文件为准

---

## 完整版（评委下载）

百度网盘：https://pan.baidu.com/s/15cW9VHoEhEVF6DPiRfrewQ?pwd=yqb9  
提取码：`yqb9`  
文件夹：`华为杯E题_完整版附件`  
解压后权重在：`weights/seed_{1111,1112,1113}/best_*.pt`
