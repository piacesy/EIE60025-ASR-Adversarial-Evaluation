# EIE60025 课程项目

## 多架构语音识别系统的对抗鲁棒性与迁移性评估

[GitHub 仓库](https://github.com/piacesy/EIE60025-ASR-Adversarial-Evaluation) · [课程提交对应的代码版本 905f1ec](https://github.com/piacesy/EIE60025-ASR-Adversarial-Evaluation/tree/905f1ec16e00caf143aa22d59b1872b8c0e76b81)

[课堂汇报](presentation.pptx) · [模型实验复跑指南](REPRODUCE.md) · [源码导读](code/AsrAttackLab/README.md)

[报告 PDF](report.pdf) · [LaTeX 源文件](report.tex) · [方法汇总](outputs/summary/method_summary.csv) · [工具使用与代码来源](AI使用说明.md)

报告第 1 至 7 页采用三轮主实验记录。第 5 页表 6 和第 7 页 HMM 查询等补充对照只使用第一轮种子。最后一页列出诚信声明、工具使用情况和第三方来源。

## 快速核验

克隆仓库或解压后，在项目根目录运行以下任一命令。默认模式使用 Python 3.9 及以上版本的标准库，不需要 GPU 或模型下载。它会从逐条 CSV 复算主要统计量，核对种子、波形摘要、曲线和文件清单。校验过程只读，不会重新训练模型或生成评测音频。

```bash
bash run.sh
python3 main.py verify
```

## 复算统计表

使用 Python 3.12 和 NumPy，执行以下命令即可离线复算。绘图环境的版本记录见 [绘图依赖](tools/paper/requirements.txt)。仅复算统计表无需 Matplotlib。

```bash
python3 main.py reproduce
```

程序先核验提交文件，再从三轮逐条记录和解码检查点重建 6 张表，分别对应说话人配对区间、重复命中、迁移矩阵、时长分组、按源端命中情况统计的迁移结果和累计命中曲线。程序逐项对照归档表并将通过核验的结果写入 `build/paper/`。原始波形包络与示例转录需要音频和模型，因此只作为已有绘图输入保留。

## 重新运行模型实验

原实验使用 Linux、Python 3.12.3 和 9 个后端环境。按[复跑指南](REPRODUCE.md)准备外部音频、模型权重、上游源码及运行环境后，执行 `bash run.sh experiment check` 检查输入，再用 `bash run.sh experiment run` 启动三轮评测。运行结果与仓库内的 `outputs/` 分开保存。可以用环境变量 `PYTHON` 选择入口解释器。

## 文件与目录

| 位置 | 用途 |
| --- | --- |
| [code/AsrAttackLab](code/AsrAttackLab/) | 核心实验源码、预处理脚本、模型适配、配置及测试。外部音频按样本编号放在 `code/AsrAttackLab/datasets/` 下 |
| [code/Common200DlcOps](code/Common200DlcOps/) | 多机分片、恢复、审计与三轮统计相关源文件 |
| [tools/paper](tools/paper/) | 论文统计与绘图脚本、独立的绘图环境依赖 |
| [figures](figures/) | 编译论文所需的 3 张 PDF 插图 |
| [tools/packaging](tools/packaging/) | `check.py` 校验文件与结果。`pack.py` 只打包清单内的文件。历史归档脚本 `extract.py` 和 `materials.py` 依赖原实验工作区，复算和复跑均无需执行 |
| [data](data/) | 语音配对、模型、校准和实验协议 |
| [outputs](outputs/) | 主实验及单轮补充实验的逐条记录和汇总 |

## 从哪里开始

1. 打开 [方法汇总](outputs/summary/method_summary.csv)。每行对应一个阶段、一种方法和一个指标。筛选 `stage=source` 和 `metric=target_exact_rate` 可查看源模型完整命中率。筛选 `stage=transfer` 和 `metric=wer_increase` 可查看接收模型的词错误率增量。
2. 要看单个系统，先在 [模型表](data/models.csv) 查看编号，再到 [源模型分组表](outputs/summary/source_by_seed.csv) 或 [迁移分组表](outputs/summary/transfer_by_seed.csv) 中按编号和方法筛选。
3. 要追溯单条语音，使用同一基础种子目录中的 `source_observations.csv` 和 `transfer_observations.csv`，以 `source + variant + id` 关联。加入 `receiver` 后可唯一确定一次迁移。对应的音频摘要 `waveform_sha256` 应一致。
4. 需要检查原始输入时，在 [配对清单](data/test_pairs.csv) 中查找同一个 `id`。数据来源、清单版本及输入文件说明见 [数据说明](data/README.md)。

## 数据范围

| 目录 | 内容 | 记录数 |
| --- | --- | ---: |
| [outputs/observations](outputs/observations/) | 三轮主实验，每轮 11 个源模型、4 种定向配置、200 条相同语音 | 26,400 条源结果 |
| [outputs/observations](outputs/observations/) | 每个源结果在另 12 个接收系统上的转录评估 | 316,800 条迁移 |
| [outputs/summary](outputs/summary/) | 分种子、跨种子及配对差值统计 | 7 个 CSV |
| [outputs/paper](outputs/paper/) | 按说话人配对的区间、分组统计、绘图数据和示例转录 | 8 个 CSV |
| [outputs/curves](outputs/curves/) | 全量解码检查点及固定示例的逐步记录 | 580,800 和 66,000 行 |
| [outputs/single_seed](outputs/single_seed/) | 首轮额外对照，只运行 1 个种子 | 4,000 条源结果和 7,200 条迁移 |

三轮基础种子按 `seed1`、`seed2`、`seed3` 的顺序依次为 20261116、20262116、20263116。每条样本的实际种子为基础种子加 `cohort_index`。三轮重复使用同一批 200 条语音。不要将其计为 600 条独立语音。

归档实验使用独立随机数生成器控制抽样和攻击初始化。复跑入口还会设置 Python、NumPy 和 PyTorch 的全局随机种子。设置范围及不同硬件下的限制见[复跑指南](REPRODUCE.md)。

主实验包括定向 PGD 和分别采用 wav2vec 2.0、HuBERT、WavLM 的三种 ARO 配置。两个 HMM 系统在主实验中只作接收模型。单轮补充对照包括非定向 PGD、两种 HMM 的查询实验、A03 上的 C&W、固定权重 ARO、FLAMA 与缩放对照。跨种子统计均不包含这些单轮记录。

## 表中数值如何解释

| 字段 | 含义 |
| --- | --- |
| `target_exact`、`target_exact_rate` | 规范化转录与目标全文是否完全一致，以及对应比例。只有定向实验用它判断成功 |
| `clean_wer` | 对干净语音转录的词错误率 |
| `adversarial_wer`、`wer` | 源模型及接收模型在评测语音上的词错误率，按语句等权平均，插入错误较多时可大于 1 |
| `wer_increase` | 同一个模型、同一条语音的评测 WER 减去干净 WER。乘 100 后单位为百分点 |
| `target_cer` | 以目标文本为参照的字符错误率 |
| `sample_sd` | 三个种子各自均值的样本标准差，分母为 2 |
| `mean_delta_vs_pgd`、`mean_delta` | 同种子、同系统下，各配置的指标减去对应定向 PGD 指标，再对种子求平均 |
| `target_exact_changed` | 三次运行中完整命中状态有变化的语音数。该计数在同一组不同指标行中重复出现，不能相加 |

源模型汇总对 11 个系统等权，迁移汇总对 132 个有向模型对等权。完整命中比例的单位为小数。WER 增加可以说明转录错误变多，不能据此认定目标文本已被完整识别。

## 核对论文中的图表

| 位置 | 数据与统计口径 |
| --- | --- |
| 第 1 页表 1、第 6 页时长分组及随机初值分析 | [时长分组](outputs/paper/duration_breakdown.csv) 的 `all` 行代表全部语音。数据描述列在不同方法下重复，只需查看一种方法 |
| 第 3 页表 3 和图 1 | [分模型统计](outputs/summary/source_stability.csv)、[重复命中情况](outputs/paper/repeated_outcomes.csv)、[累计命中数](outputs/paper/cumulative_hits.csv)。原始 WER 取定向 PGD 的 `clean_wer` 三轮均值。表 3 粗体显示各模型四种配置中最高的 `target_exact_rate` 均值，并列时均标出。累计曲线记录截至某一步至少完整命中过一次的比例。第 5.2 节按同一模型和语音 ID 关联三轮定向 PGD 的源记录，三轮的 `target_exact` 之和为 1 或 2 时计入表 3 末列。分母为 11 个模型各自评测的 200 条语音，共 2,200 组 |
| 第 4 页表 4 和图 2 | [迁移汇总](outputs/summary/method_summary.csv)、[按源模型是否命中分组](outputs/paper/conditional_transfer.csv)、[有向模型对](outputs/paper/receiver_matrix.csv)。图中排除相同模型间的迁移 |
| 第 5 页图 3、表 5 | [波形包络](outputs/paper/example_envelope.csv) 和 [示例转录](outputs/paper/example_texts.csv)。数据由首条语音的原始和保存波形以及对应转录提取。每 3 毫秒取 48 个采样点的极值。包络仅供绘图，无法恢复原始波形或独立复算 SNR。SNR 见第一轮源结果 |
| 第 5 页表 6 和第 7 页补充分析 | 表 6 的定向 PGD 取自[第一轮主实验](outputs/observations/20261116/source_observations.csv)中的 A03 与 `PGD-targeted`。其余行及 HMM 对照取自[单轮源记录](outputs/single_seed/source_observations.csv)，按模型与方法分组。SNR 均值排除零扰动 |
| 第 6 页表 7 | [配对区间](outputs/paper/speaker_paired_ci.csv)。在每位说话人内保留全部配对记录，按 40 位说话人有放回重采样 10,000 次，随机种子为 20261123。带 `_pp` 的字段单位为百分点 |

摘要和第 7 节中各模型的增幅按表 3 对应的未舍入数据计算。对每个模型，取三种 PGD + ARO 配置中最高的整句命中率减去 PGD 的命中率。5 个模型的差值为正，其中 4 个低于 1 个百分点，最大值为 2.67 个百分点。第 5.6 节在 11 个神经模型上分别统计第一轮定向 PGD 的 `target_exact` 和单轮非定向 PGD 的 `untargeted`，各有 2,200 次测试。

第 6.1 节采用描述性比较。读取 [分模型统计](outputs/summary/source_stability.csv) 中定向 PGD 的 `clean_wer` 和 `target_exact_rate` 三轮均值。将 11 个源模型两两配对，每对只计算一次。原始语音 WER 之差的绝对值小于 0.01 的共有 12 对。对这些模型对的整句命中率取绝对差，再取中位数，换算为 49.33 个百分点。计算使用未四舍五入的数值。

摘要中 57.46% 的分母为四种配置合计的 316,800 次转录。将 [重复实验统计](outputs/paper/repeated_outcomes.csv) 中 `stage=transfer` 的 `wer_rise_total` 相加，得到 182,024 次 WER 上升的记录。第 5.4 节比较的是 11 个源模型中可以互换角色的 55 对，每一对的两个方向都取 [迁移矩阵](outputs/paper/receiver_matrix.csv) 中定向 PGD 的 `delta_wer_pp`。

### 重新生成论文

只编译论文时，保留 `report.tex` 和 `figures/` 的相对位置即可。实测使用 Tectonic 0.17.0、ctexart 和 Fandol 字体。若本地没有相应 TeX 资源，首次编译需联网获取。

```bash
mkdir -p build
tectonic --outdir build report.tex
```

如需复算统计并重绘图表，建议在仓库副本中操作。使用 Python 3.12 及 [绘图依赖](tools/paper/requirements.txt)，另需 Noto Sans CJK 字体，可用环境变量 `CJK_FONT` 指定字体文件。以下命令会覆盖六张派生统计表和三张插图，保留示例包络和转录作为绘图输入。重新编译后可在 `build/report.pdf` 查看结果。不同字体或编译环境可能造成文件摘要变化。

```bash
python3 -B tools/paper/analysis.py
python3 -B tools/paper/figures.py
```

## 核查曲线和文件

`outputs/curves/decode_checkpoints.csv.gz` 收录主实验的全部解码检查点。步数 −1 表示干净输入，0 表示初始化，之后每 25 步记录一次，最后为第 500 步。按基础种子、源模型、方法、语音 ID 排序后查看 `target_exact`、`target_cer`、`target_wer`、`linf`、`rms`。每个检查点记录的是该步候选，最终输出来自候选选择，第 500 步的记录可能与保存结果不同。

`outputs/curves/example_steps.csv.gz` 对固定样本 `2830-3980-0064` 保留每个方法、模型、种子全部 500 步的损失、梯度范数和用时。该样本为封存清单的第 1 条。不同模型的损失标度可能不同。

可用支持 gzip 的工具解压，或在本目录中执行以下只读检查。第一条命令核验目录所附文件，后两条检查压缩流并显示解码记录的前几行。

```bash
sha256sum -c SHA256SUMS
gzip -t outputs/curves/*.csv.gz
gzip -cd outputs/curves/decode_checkpoints.csv.gz | head -n 5
```

环境说明见 [environments/README.md](environments/README.md)。本目录不含原始音频、模型权重、机器登录信息或平台作业记录。
