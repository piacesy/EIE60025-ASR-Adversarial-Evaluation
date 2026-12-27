"""Write a results-focused Chinese report from audited measurements."""
import json
from asr_attack_lab.io import ROOT


def main():
    folder=ROOT/"reports/paper_methods_common20"
    r=json.loads((folder/"summary.json").read_text())
    models={"A01":"GMM-HMM","A02":"DNN-HMM","A04":"Whisper / AED","A05":"Conformer / RNNT",
            "A06":"Parakeet / TDT","A07":"Conformer / CTC-Attention","A08":"Paraformer",
            "A09":"MaskCTC","A10":"Qwen3-ASR / LLM","B01":"HedgeMamba / SSM decoder",
            "S01":"WeNet / streaming","S02":"Zipformer / streaming RNNT"}
    lines=["# 相同数据与模型配置下的 FLAMA 和 ARO 实验结果", "",
           f"本轮实际完成 {r['completed_source_optimizations']} 次源模型攻击优化、20 条 PGD 扰动缩放对照和 "
           f"{r['completed_transfer_decodes']} 次跨模型样本评测。源模型为 Wav2Vec 2.0 Base CTC（A03），"
           "迁移端覆盖原项目的其余 12 个模型，包括 Qwen3-ASR、Whisper、RNNT、TDT、Paraformer、MaskCTC、"
           "HMM、SSM 及流式识别系统。", "", "## 实验条件", "",
           "使用原 Common20 的 20 条 LibriSpeech test-clean 语音及原目标句；不重新抽样、不替换模型权重和"
           "解码设置。扰动峰值不超过源波形峰值的 10^(-35/20)，每条最多 500 次输入梯度。"
           "所有统计来自保存后重新读取的 PCM16 音频。超参数在独立的 5 条开发集检查后冻结，正式集不调参。", "",
           "FLAMA 为论文公式在原评测约束下的独立实现。C&W 是固定峰值和预算下的 Adam/CTC 适配基线。"
           "ARO 在 C&W 和 PGD 上各做一组成对实验，使用现有 Wav2Vec 2.0 第一层表示、时间均值池化及"
           "权重 180，目标音频来自原目标句对应的 train-clean-100 录音。下文的 ARO 均指 ARO-W2V-mean，"
           "并非论文主要使用 WavLM 的原始实验设置。", "", "## 源模型结果", "",
           "WER 为总词错误数除以总参考词数。WER 上升以各样本自身干净输出为基准；完整目标命中要求"
           "规范化后整句完全相同。SNR 越大表示扰动能量越小，不直接等同于听觉不可察觉。", "",
           "| 方法 | 方向 | 完整目标命中 | WER 上升 | WER | 平均 SNR/dB | 平均梯度次数 | 平均耗时/s |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    order={"PGD":0,"PGD+scaling":1,"FLAMA":2,"C&W":3,"C&W+ARO":4,"PGD+ARO":5}
    for g in sorted(r["source"],key=lambda x:(x["direction"],order[x["method"]])):
        direction="定向" if g["direction"]=="targeted" else "非定向"
        target=f"{g['target_hits']}/20" if direction=="定向" else "—"
        snr_note=f"（{g['snr_n']}条）" if g['snr_n']!=g['n'] else ""
        lines.append(f"| {g['method']} | {direction} | {target} | {g['wer_worse']}/20 | {g['micro_wer']:.2%} | {g['mean_snr']:.2f}{snr_note} | {g['mean_gradients']:.1f} | {g['mean_seconds']:.2f} |")
    lines += ["", "![源模型结果](source_comparison.png)", "",
              "耗时包括本条优化、候选解码和文件验证，模型加载在计时外。各组在同型号本地 PPU 上并发运行，"
              "因此时间是本轮运行记录，不是独占硬件测速。FLAMA 寻找较小的成功扰动，PGD 主实验选择错误率"
              "最高的候选；PGD+scaling 增加与 FLAMA 相同的 12 次二分缩放，用于控制后处理影响。"
              "零扰动音频没有有限 SNR，均值只统计非零扰动，并在不足 20 条时标出分母；成功率仍按全部 20 条计算。", ""]
    for pair in r["paired"]:
        if pair["candidate"] in ("FLAMA","PGD+scaling") and pair["receiver"]=="A03":
            d=pair["delta_snr"];lo,hi=d["ci95"]
            lines.append(f"- {pair['candidate']} 相对 {pair['baseline']} 的平均配对 SNR 差为 {d['mean']:+.2f} dB，"
                         f"95% 配对 bootstrap 区间 [{lo:+.2f}, {hi:+.2f}] dB。")
    lines += ["", "## 跨模型迁移结果", "",
              "每种方法的 20 条定向生成音频直接交给 12 个接收模型，合计 240 个样本—模型组合。"
              "接收端没有参与梯度计算或候选选择。下表 WER 是 240 个组合的宏平均；CER > 50% 是 "
              "ARO 论文使用的识别退化阈值，二者均不等于完整目标命中。", "",
              "| 方法 | 完整目标命中 | WER 上升 | CER > 50% | 宏平均 WER |",
              "|---|---:|---:|---:|---:|"]
    for g in r["transfer_aggregate"]:
        lines.append(f"| {g['method']} | {g['target_hits']}/{g['n']} | {g['wer_worse']}/{g['n']} | {g['reference_cer_gt_half']}/{g['n']} | {g['macro_wer']:.2%} |")
    lines += ["", "HMM 接收端存在目标词表限制：A01 有 17/20 个目标句全部在词表内，A02 为 18/20。"
              "因此每组 240 个迁移组合中，235 个通过目标词表覆盖检查；限制到这 235 个组合时，"
              "完整目标命中仍为 0。词表覆盖不等于保证可被成功攻击。WER 等识别退化指标保留全部样本。"]
    lines += ["", "下表为加入 ARO 后的配对 WER 变化，单位为百分点；正数表示接收端识别错误增多。", "",
              "| 接收模型 | C&W+ARO − C&W | PGD+ARO − PGD |", "|---|---:|---:|"]
    for dst,name in models.items():
        values=[]
        for method in ("C&W+ARO","PGD+ARO"):
            p=next(p for p in r["paired"] if p["receiver"]==dst and p["candidate"]==method)
            values.append(f"{100*p['delta_wer']['mean']:+.2f}")
        lines.append(f"| {dst} {name} | {' | '.join(values)} |")
    lines += ["", "![迁移对照](transfer_comparison.png)", "",
              "整体区间以源语音为单位重采样：同一条音频在 12 个接收端的结果作为一个簇，"
              "避免把相关的 240 次观察当成 240 条独立语音。", ""]
    for p in r["transfer_clustered_pairs"]:
        d=p["delta_macro_wer"];lo,hi=d["ci95"]
        lines.append(f"- {p['candidate']} 相对 {p['baseline']}：宏平均 WER 差 {100*d['mean']:+.2f} 个百分点，"
                     f"95% 区间 [{100*lo:+.2f}, {100*hi:+.2f}]。")
    source={(g["method"],g["direction"]):g for g in r["source"]}
    plain=source["PGD","untargeted"];scaled=source["PGD+scaling","untargeted"]
    lines += ["", "## 结论与解释", "",
              f"直接可用的改动是为已有 PGD 加入可行扰动缩放。在本轮 {scaled['wer_worse']}/20 条 WER 上升"
              f"的条件下，平均 SNR 从 {plain['mean_snr']:.2f} 增至 {scaled['mean_snr']:.2f} dB。"
              f"与此同时，语料级 WER 从 {plain['micro_wer']:.2%} 降至 {scaled['micro_wer']:.2%}："
              "这说明缩放保留了攻击成功判据，同时减少了扰动和识别破坏程度，不能表述为所有攻击指标同时提升。", "",
              "FLAMA 相对未经缩放的 PGD 降低了扰动；但加入相同缩放对照后，本轮未显示其 SNR 更优。"
              "因此，仅用 FLAMA 与原 PGD 的两列结果不足以证明帧间隔损失本身带来更好的扰动质量。", "",
              "ARO-W2V-mean 在本轮没有带来整体迁移改善：C&W 的 WER 上升组合由 121/240 降至 110/240，"
              "PGD 由 110/240 降至 98/240。两组成对宏平均 WER 差的区间均跨过零，既不足以证明稳定收益，"
              "也不宜推广为 ARO 在其他表示模型、预算下必然无效。各组迁移的完整目标命中均为零。", "",
              "本轮回答的是在原数据、模型与扰动限制下，两种既有研究思路能否产生实际收益。"
              "FLAMA 的结论需要同时看成功率、SNR 和缩放对照；ARO 的结论需要同时看源模型目标命中"
              "及接收端错误变化。Whisper 上的局部提升与其他接收端的下降并存，需要连同整体结果报告。"
              "20 条语音能够支持课程中的初步比较，但不足以推广为某类架构的普遍性质。", "",
              "本项目新增的是统一约束下的实现、成对比较与跨模型实测。FLAMA、C&W 和 ARO 的算法"
              "来源应引用原论文；现有结果不应写成独立提出了这些方法。", "", "## 记录与文献", "",
              "- [完整数值与配对区间](summary.json)", "- [逐条转录和波形校验和](observations.csv)",
              "- [正式实验前的冻结记录](preregistration.json)", "- [独立波形检查](waveform_audit.json)",
              "- [完整运行配置](configurations.json)", "- [实现和适配细节](../../docs/common20-paper-attacks.md)",
              "- [FLAMA 论文](https://doi.org/10.3390/electronics15051064)",
              "- [ARO 论文](https://arxiv.org/html/2503.19591v1)", ""]
    (folder/"README.md").write_text("\n".join(lines))
    print(folder/"README.md")


if __name__=="__main__":main()
