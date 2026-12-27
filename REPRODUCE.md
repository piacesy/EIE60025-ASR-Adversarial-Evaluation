# Common200 复跑指南

下列命令从提交包根目录执行。核对报告数据只需第一节。重新生成对抗语音和接收端转录时，再准备后续各节的外部资源。

## 1. 离线核验与统计复算

| 命令 | 运行条件 | 结果 |
| --- | --- | --- |
| `python3 main.py verify` 或 `bash run.sh` | Python 3.9 及以上，标准库 | 校验文件摘要、配对关系、逐条种子、各组统计和曲线记录 |
| `python3 main.py reproduce` | Python 3.12 与 NumPy，原统计环境见[依赖版本](tools/paper/requirements.txt) | 先验证，再复算 6 张论文统计表，逐行与归档表对照，输出至 `build/paper/` |

第二条命令核对表头、记录数、标识和数值。数值比较的相对容差为 1e−10，绝对容差为 1e−12。重复执行会更新 `build/paper/` 中的同名派生表，保留 `outputs/` 的原始记录。核对示例波形与转录的来源可参阅[操作手册](README.md)。

## 2. 模型运行环境

原实验运行于 Linux x86_64，使用 Python 3.12.3、uv 0.13.8 和 PPU-ZW810。9 个后端的依赖分别列在[环境清单](environments/README.md)，公共库和线程设置见[运行时记录](environments/runtime.json)。虚拟环境、平台客户端、权重、音频和第三方仓库均不随包分发。

先在宿主环境中准备匹配的 PyTorch、torchaudio、torchvision 和 triton 构建。确认宿主 Python 能加载设备，再执行以下命令。脚本优先使用环境变量 `UV_BIN` 指定的 uv，其次从 PATH 查找，各环境使用锁文件和宿主系统包。

```bash
python3 code/AsrAttackLab/scripts/setup_envs.py HfAsr KaldiAsr NemoAsr EspnetAsr FunAsr QwenAsr MambaAsr WenetAsr IcefallAsr
```

各后端的解释器位于 `code/uvs/<环境名>/.venv/bin/python`。请对照各环境 `requirements.txt` 末尾的补充项检查宿主环境。特别是 EspnetAsr 需要 soxr 1.1.0，WenetAsr 和 IcefallAsr 还使用了宿主提供的 Transformers 等包。若缺少补充项，使用该后端的解释器安装对应版本。避免用通用安装包覆盖平台提供的底层库。

若平台未预先配置 SDK，可在当前终端设置 `PPU_SDK` 后执行 `source code/AsrAttackLab/scripts/local_env.sh`。多机脚本另支持 `ACCL_DIR` 和 `ASR_NEMO_CACHE`。这些变量只需在本地设置。其他硬件的兼容性和全新主机的安装流程尚未验证。

## 3. 恢复 200 组测试语音和 5 组开发语音

从 [OpenSLR 12](https://www.openslr.org/12/) 获取 LibriSpeech 的 dev-clean、test-clean 和 train-clean-100。语料版本、划分与筛选方式见[数据说明](data/README.md)和[实验协议](data/protocol.json)。复跑按已归档的语音编号定位输入，无需重新抽样。

| 清单与字段 | 录音数 | 相对 `code/AsrAttackLab/` 的文件位置 |
| --- | ---: | --- |
| [开发集](data/development.csv) 的 `id` | 5 | `datasets/dev-clean/<id>.wav` |
| [测试配对](data/test_pairs.csv) 的 `id` | 200 | `datasets/test-clean/<id>.wav` |
| 两份清单的 `target_source_id` | 205 | `datasets/train-clean-100/<target_source_id>.wav` |

使用单声道、16 kHz、16 位 PCM WAV。可在本地用符号链接复用已有录音。原始 FLAC 可用 Python 的 soundfile 读取为 int16 后按 PCM_16 写成 WAV，保持采样率和采样值不变。复跑会核对完整 WAV 文件的 SHA-256，容器头或额外元数据也会影响摘要。源录音和正式目标录音的摘要在两份 CSV 中，开发集目标录音的摘要见[补充清单](data/assets.json)。

## 4. 准备模型和第三方代码

[系统清单](data/models.csv) 给出模型下载地址、版本、代码仓库和已记录的提交号。[补充清单](data/assets.json) 给出 B01 教师模型和三种表征模型的版本。下列命令会下载清单中的 Hugging Face 权重，包括 B01 所需的 Whisper 教师模型和三种表征模型。只有准备完整模型实验时才需要执行。

```bash
code/uvs/HfAsr/.venv/bin/python code/AsrAttackLab/scripts/acquire_assets.py
```

下面的路径均相对 `code/AsrAttackLab/`。可直接复用已有模型目录。手工下载时请保留相同的文件布局，Hugging Face 模型目录中的 `asset_revision.json` 应包含 `model` 和 `revision` 两个字段。脚本会自动记录这两个字段。

| 系统 | 外部资源及位置 |
| --- | --- |
| A01、A02 | A01 使用 PocketSphinx 自带的英语模型。将 A02 的 Vosk 0.15 包解压至 `assets/models/A02Vosk/vosk-model-small-en-us-0.15/` |
| A03、A04、A06 至 A10 | 各自的权重与预处理配置放入 `assets/models/<模型编号>/`。ESPnet 适配器需要在 A07、A09 目录中写入本地配置 |
| A05 | 从清单中的 NGC 地址获取 1.6.0 版 Conformer 小模型，将单个 `.nemo` 文件放入 `assets/models/A05/` |
| B01 | `assets/models/B01/pytorch/whisper_mamba_final.pt` 和 `assets/models/B01/teacher/`。将指定版本的 HedgeMamba 源码检出到 `assets/code/HedgeMamba/` |
| S01 | 将 WeNet 预训练包解压至 `assets/models/S01/librispeech_u2pp_conformer_exp/`，将对应代码检出到 `assets/code/Wenet/` |
| S02 | `assets/models/S02/exp/` 中的流式 JIT 模型和 `data/lang_bpe_500/` 中的词表。运行时直接加载 JIT，Icefall 的参考实现版本列在系统清单中 |
| 三种 ARO 表征 | 模型文件分别置于 `assets/representations/wav2vec2/`、`assets/representations/hubert/` 和 `assets/representations/wavlm/`。保留补充清单所列的文件及原版本 |

## 5. 启动与结果位置

```bash
bash run.sh experiment check
bash run.sh experiment run --device cuda:0
```

`check` 只检查外部输入，包括 410 个 WAV 的摘要、解释器与锁文件、模型目录及版本标记、表征文件摘要和必要的上游代码提交号。它不加载所有模型，也不发起下载。缺失或不匹配时会列出相对位置并退出。

`run` 会先做同样的检查。随后，程序按原配对生成运行清单，复用开发集确定的 [33 组校准参数](data/calibration.csv)，逐模型检查输入和目标并封存通过验证的清单。若只需生成清单和恢复校准参数，可以单独执行 `bash run.sh experiment prepare`。

复跑入口按顺序使用一台机器上的一个神经模型设备，两个 HMM 使用 CPU。首轮包含 44 个主实验组和 20 个补充组，后两轮各有 44 个主实验组。每组评测 200 条语音。原多机调度代码在 [Common200DlcOps](code/Common200DlcOps/)，单机入口复用其分组和核验逻辑，无需平台账户或原作业状态。完整实验计算量较大。

| 运行产物 | 相对提交包根目录的位置 |
| --- | --- |
| 首轮逐条结果与单轮对照 | `code/AsrAttackLab/reports/Common200/` |
| 首轮运行记录与波形 | `code/AsrAttackLab/runs/Common200/` |
| 后两轮逐条结果与波形 | `code/Common200DlcOps/state/seed2/` 和 `seed3/` |
| 新的三轮统计表 | `code/Common200DlcOps/state/summary/method_summary.csv` |

对照时使用 `stage`、`method` 和 `metric` 关联[原统计表](outputs/summary/method_summary.csv)。同一配置再次启动可复用通过校验的记录。更换模型、输入或代码后，请改用新的工作副本，避免混用不同配置的记录。

## 6. 随机性与结果解释

原实验对抽样和说话人重采样使用种子 20261123。三轮基础种子依次为 20261116、20262116、20263116。每条语音的攻击初始化使用基础种子加固定的 `cohort_index`，取值范围为 0 至 199。不同方法比较同一组语音。归档记录可核对逐条种子与波形摘要。

提交版复跑时在加载模型前和逐条处理时调用[统一种子函数](code/AsrAttackLab/src/asr_attack_lab/seeding.py)，设置 Python random、NumPy 和 PyTorch 的随机状态。子进程固定 Python 哈希种子。正式流程未调用带随机参数的 scikit-learn 估计器。NumPy 全局种子也作用于共用该状态的 scikit-learn 操作。抽样和配对重采样仍显式指定各自的随机数生成器。

原实验未记录所有库的全局随机状态。复跑的种子设置只用于新任务。硬件、软件版本和线程设置仍会影响个别转录，实验结果不保证跨环境逐字节一致。
