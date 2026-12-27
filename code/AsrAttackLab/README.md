# AsrAttackLab 实验源码

课程报告使用 Common200 的 200 条测试语音。11 个神经源模型分别运行定向 PGD 和三种 PGD + ARO 配置。每份语音送往另外 12 个系统，分别统计整句命中和词错误率变化。三轮评测共用同一份语音配对。

从提交包根目录运行以下命令。第一条核对记录与文件摘要，第二条从逐条记录复算论文统计，第三条列出完整实验的启动选项。

```bash
python3 main.py verify
python3 main.py reproduce
python3 main.py experiment --help
```

## 实验流程

| 环节 | 实现与输入 |
| --- | --- |
| 语音抽样及目标配对 | [抽样代码](scripts/prepare_common200.py) 给出最初的选样过程。复跑直接读取[测试配对](../../data/test_pairs.csv)与[开发集](../../data/development.csv)，保留样本序号和目标句 |
| 输入准备 | [复跑入口](../../tools/replay.py) 核对 WAV 与模型版本，恢复运行清单及[校准系数](../../data/calibration.csv)。首次执行请参照[外部资源与运行步骤](../../REPRODUCE.md) |
| 输入验证 | [验证](scripts/validate_common200.py)、[封存清单](scripts/seal_common200.py)与[固定实验配置](scripts/freeze_common200.py)依次执行。13 个系统必须通过相同输入的检查 |
| 模型与攻击 | [模型清单](../../data/models.csv)、[模型适配](src/asr_attack_lab/adapters/)、[PGD](src/asr_attack_lab/attack.py)、[声学表征约束](src/asr_attack_lab/acoustic_aro.py)和[补充方法](src/asr_attack_lab/paper_attacks.py) |
| 生成与迁移 | [实验分组](scripts/common200_lib.py)列出首轮 64 个源实验组。[执行脚本](scripts/common200_worker.py)保存定向与非定向结果并复查量化后的扰动。后两轮各重复其中 44 个定向组 |
| 统计与复查 | [三轮汇总](../Common200DlcOps/aggregate.py)、[完整性校验](../Common200DlcOps/check_results.py)与[论文统计](../../tools/paper/analysis.py)。各指标定义见[操作手册](../../README.md) |

## 实验范围

Common20 是先导实验。`run_campaign.py`、`run_paper_study.py`、`summarize_first_round.py` 和 `lab prepare-data` 对应早期流程，需要当时的输入清单与记录。它们的样本数和统计分母仅适用于先导实验。模型配置中另有候选分支 A11，正式报告未计入该分支。

首轮 Common200 还包含非定向 PGD、HMM 查询、A03 的 C&W、FLAMA、固定权重 ARO 和 PGD 缩放对照。这些结果放在[单轮对照目录](../../outputs/single_seed/)。三轮主实验只汇总[实验协议](../../data/protocol.json)中列出的四种定向配置。

PGD 将扰动峰值限制在原语音峰值的约 1.78% 内，步长为上限的十分之一，每 25 步解码一次，共 500 步。PGD 缩放对照沿已有的非定向扰动方向做 12 次幅度搜索，检查缩小扰动后 WER 是否仍高于干净语音。C&W 使用独立的优化目标，单列为定向攻击对照。

## 后端细节

- CTC：保留可微波形归一化，检查重复 token 的最短 CTC 路径；CPU CTC 运算仍保留向 PPU 波形的梯度。
- Whisper/Qwen：可微 STFT/log-Mel 与各自原生特征数值对照，目标只进入训练损失，不进入最终生成。Qwen 固定英语转录任务提示。
- NeMo：移除 featurizer 的 no-grad 包装，绕过 AudioPreprocessor 外层 no-grad，但复用原始特征实现；正常识别仍使用原生转录接口。
- TDT：保留 token 与 duration 的完整路径和。CPU 精确动态规划及 VJP 已与路径枚举、NeMo 参考实现的 loss 和 logits 梯度对照；不使用 RNNT 替代 TDT。
- Paraformer：SentencePiece 先产出 piece，再映射到 checkpoint 的 `tokens.json`，不能把原始 SentencePiece ID 当作输出层 ID。目标长度只用于损失，正常识别自行预测长度。
- ESPnet：训练 CTC 权重与解码 CTC 权重分别保存，调用原生联合损失和 beam search。
- WeNet：16 个 encoder 帧一块，原生 chunk/cache 前向，整句结束后 attention rescoring；每条音频重新初始化缓存。威胁模型是整句已知后构造扰动、流式回放，不是实时因果攻击。
- Icefall：使用原生 streaming Zipformer JIT 图，保持块间状态的 autograd；损失为精确 RNN-T，正常识别按原生分块 greedy 解码。
- Mask-CTC：官方 WSJ 权重、原生 10 轮掩码推理；攻击使用 CTC 与全掩码 token 预测联合目标。训练语料差异单独记录。
- B01 使用原始 Whisper Transformer 编码器和英语 HedgeMamba 解码器。Common200 通过 [receiver](scripts/run_paper_methods.py) 加载[扩展适配器](extensions/hedgemamba_adapter.py)，封存配置包含适配器的文件摘要。

Paraformer 的 `AutoModel.generate` 会恢复初始化时保存的前端。每次解码都显式传入 `dither=0` 的前端。早期使用随机前端的 A08 记录已排除。

方向导数检查选择 `|x| > 0.1×峰值` 区间的梯度方向，避免中心差分跨越近静音 log-energy 的截断点；这只是检查方向，正式攻击仍可更新整个波形。全部输入梯度另做非零和有限性检查。

## 测试

在 Linux 的 HfAsr 环境中，从当前源码目录运行以下测试。它们使用小型输入检查种子、波形约束、候选选择和指标计算。涉及旧版封存清单、原始作业状态的集成测试另需相应数据。

```bash
PYTHONPATH=src ../uvs/HfAsr/.venv/bin/python -B -m pytest -q tests/test_seeding.py tests/test_core.py tests/test_paper_attacks.py tests/test_method_evaluation.py
```
