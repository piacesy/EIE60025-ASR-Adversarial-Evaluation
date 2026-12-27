# 输入数据和模型索引

语料为 LibriSpeech ASR，来源为 Panayotov、Chen、Povey 和 Khudanpur 的英语朗读语音语料库。可从 [OpenSLR 12 官方下载页](https://www.openslr.org/12/) 取得三个对应分区。语料按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。清单使用公开样本编号和转录，另记录筛选、分组、配对和规范化后的文本。原实验使用的 [数据仓库](https://huggingface.co/datasets/openslr/librispeech_asr) 版本标识见 `protocol.json`。

| 原分区 | 本次用途 | 索引 |
| --- | --- | --- |
| dev-clean | 开发阶段校准，5 条 | development.csv |
| test-clean | 评测源语音，40 位说话人各 5 条 | test_pairs.csv 的 id |
| train-clean-100 | 主实验的目标录音与文本，200 条 | test_pairs.csv 的 target_source_id |

评测使用冻结模型。开发集与正式测试集的源录音和说话人分别核对，均无交集。早期探索实验与本次测试集无同一条源录音，但存在 20 位相同说话人。目标录音只供配对使用。本目录不包含模型预训练数据，无法据此核实各发布方的预训练集重叠情况。

原音频按单声道、16 kHz、16 位 PCM WAV 记录。源语音筛选时长为 2 至 8 秒，按 2 至 4 秒、4 至 6 秒、6 至 8 秒分层，分别有 67、67、66 条。抽样种子为 20261123。每条源语音对应一条独立目标录音，目标长度为 4 至 8 个词，经过两个 HMM 词表及各模型长度检查。用原始语料恢复样本时，应按 ID 关联，避免依赖下载后的文件顺序。

- `test_pairs.csv` 保留源文本、目标文本、说话人、分区、时长和 0 至 199 的固定序号。两个 SHA-256 字段对应实际使用的 WAV 文件。不同封装的 FLAC 或重新编码后的 WAV 可能有不同摘要。
- `models.csv` 列出 13 个实际评测系统。A10 为 Qwen3-ASR-0.6B。B01 的编码器为 Whisper，解码器为 HedgeMamba。未参与正式实验的候选系统不在表中。空白版本字段表示该项没有单独记录仓库修订号。
- `calibration.csv` 列出 11 个神经源模型与 3 种表征的 33 组校准记录和表征权重版本。
- [assets.json](assets.json) 记录 5 条开发集目标录音的 WAV 摘要、3 个声学表征模型的版本与文件摘要，以及 B01 所用 Whisper 教师模型的版本。录音、模型权重和虚拟环境均由运行者在本地准备。
- `protocol.json` 记录抽样、种子、输入清单摘要、方法名称和评测规模。原清单摘要用于追溯封存版本。当前导出已移除本地路径，文件本身的摘要以根目录 SHA256SUMS 为准。
