# SCI公开数据准备清单

核查日期：2026-11-15。当前只核查获取入口，**尚未下载公开基准特征**。本包内完整比赛数据仍是比赛子集，不能改名为标准MOSEI。

| 数据集 | 建议包内位置 | 获取与核验状态 |
| --- | --- | --- |
| MOSI | `data/public/mosi/` | 待下载；需核验官方划分、特征版本、文本BERT后端和零标签指标口径 |
| MOSEI | `data/public/mosei/` | 待下载；需核验完整公开划分及与比赛数据的ID重叠 |
| CH-SIMS | `data/public/ch_sims/` | 待下载；需核验中文文本后端、模态维度及[-1,1]情感范围 |

数据入口以维护者页面为准：[MMSA 官方仓库 Datasets](https://github.com/thuiar/MMSA#2-datasets) 提供MOSI、MOSEI、CH-SIMS的原始视频、特征和标签下载入口；其说明指出不做端到端原视频训练时无需下载全部原视频。

页面列出的百度网盘入口为 `https://pan.baidu.com/s/1a1bDX5htPsZjsRyHcvCKHw?pwd=qq0b`，提取码qq0b；另有 [Google Drive](https://drive.google.com/drive/folders/1A2S4pqCHryGmiqnNSPLv7rEg63WvjCSk)。本轮能确认仓库给出这些入口，未核验网盘内具体文件是否均可下载，百度页面工具无法打开；不把链接可见等同于数据已取得。

[CMU Multimodal SDK 官方仓库](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK) 提供MOSI/MOSEI获取与对齐流程，并指向 [MultiBench](https://github.com/pliang279/MultiBench) 的预对齐资料。不同来源特征不能直接混用，选定一种统一协议后为所有基线固定同一版本。

公开数据入库时保存：原下载文件名、来源URL、获取日期、许可/使用条件、SHA-256、特征维度、文本tokenizer及预训练模型标识、序列长度、train/valid/test样本ID和标签规则。本文先采用特征级实验，原视频仅在解释核查或新的特征提取实验确有需要时另备。

目前不提供“下载并一键训练”的虚假入口：现有模型的74/35维、英文BERT和3tanh回归头均需按实际公开数据接口配置化后，才可执行统一公开基准实验。
