# 环境版本记录

外部资源目录、环境创建、输入检查与执行命令见[复跑指南](../REPRODUCE.md)。本目录只包含版本记录。各后端的 uv 锁文件保存在[环境快照](../code/AsrAttackLab/environments/)中。

实验基于 Linux x86_64、Python 3.12.3、uv 0.13.8 和 PPU-ZW810。运行时提供兼容 CUDA 12.9 的 PyTorch 和 torchaudio 2.9.0。根目录的 `requirements.txt` 记录宿主提供的公共底层版本，`runtime.json` 另存设备、线程和原始 torch 包摘要。

每个后端目录中的 `requirements.txt` 引用公共清单，随后列出按本项目 uv 锁文件导出的依赖。不同后端的 Transformers 版本不同，应各自使用独立的 Python 环境。依赖中已列明 ESPnet 运行时补装的 soxr 1.1.0，以及两个流式环境使用的若干宿主包。

| 环境 | 对应模型 |
| --- | --- |
| KaldiAsr | A01、A02 |
| HfAsr | A03、A04 |
| NemoAsr | A05、A06 |
| EspnetAsr | A07、A09 |
| FunAsr | A08 |
| QwenAsr | A10 |
| MambaAsr | B01 |
| WenetAsr | S01 |
| IcefallAsr | S02 |

清单按原环境记录。PPU 专用构建需要匹配的运行时，公共包源上的同版本包未必适用。已有虚拟环境共享宿主的系统包。版本核对覆盖了当前平台适用的清单项，尚未在空白机器验证安装。特定模型还依赖开源代码与权重，版本和来源见 [模型表](../data/models.csv)。

接收系统 A01 使用 1 个 CPU 线程，A02 使用 4 个线程，神经模型的 OMP 和 MKL 线程数均为 2。原实验发现 A02 在不同线程数下可能出现个别干净转录差异，核查时应保持设置一致。
