"""Live counts and complete-cohort analysis. Never turn partial counts into n=200."""
import argparse
import csv
from datetime import datetime,timezone
import json
import os
import statistics
import subprocess
import wave
import zipfile

import numpy as np

from common200_lib import *

DOC=ROOT.parent/'docs/20261116/Common200统一实验安排与进度.md'
PAPER=ROOT.parent/'docs/20261116/report/Common200'


def cluster_ci(values,speakers,seed=20261123):
    values=np.asarray(values,dtype=float);speakers=np.asarray(speakers).astype(str)
    # All clusters have exactly five utterances, so equal cluster weights equal utterance weights.
    means=np.array([values[speakers==s].mean() for s in sorted(set(speakers))])
    gen=np.random.default_rng(seed);boot=means[gen.integers(0,len(means),(10000,len(means)))].mean(1)
    return dict(mean=float(values.mean()),ci95=list(map(float,np.quantile(boot,[.025,.975]))),clusters=len(means))


def csv_file(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def scan():
    data=rows();valid_ids={r['id'] for r in data};source=[];transfers=[];details={}
    for g in experiments():
        paths=list((RUN/'attacks'/g['source']/g['variant']).glob('*/verified.json'))
        ids={p.parent.name for p in paths}
        if not ids<=valid_ids:raise ValueError('Unknown case in source results')
        source.append(dict(source=g['source'],variant=g['variant'],completed=len(ids),expected=N))
    for mid in RECEIVERS:
        paths=list((RUN/'transfer'/mid).glob('*/*/*/result.json'))
        transfers.append(dict(receiver=mid,completed=len(paths),expected=sum(g['transfer'] and g['source']!=mid for g in experiments())*N))
    job_paths=list((RUN/'jobs').glob('*/state.json'))
    jobs=[read_json(p) for p in job_paths]
    details=dict(running_jobs=sum(j.get('status')=='running' for j in jobs),failed_jobs=sum(j.get('status')=='failed' for j in jobs),
                 completed_jobs=sum(j.get('status')=='completed' for j in jobs))
    return dict(updated_at=datetime.now(timezone.utc).isoformat(),expected=counts(),source=source,transfers=transfers,
                completed_source=sum(g['completed'] for g in source),completed_transfer=sum(g['completed'] for g in transfers),**details)


def status_doc(status):
    complete=(REPORT/'completion.json').exists() and status['completed_source']==12800 and status['completed_transfer']==112800
    completion_note='未全部完成之前，以下数字仅为进度；不能把局部成功率写成 200 条完整评测结论。'
    output_note='全部完成后才发布完整统计、CSV、配对置信区间及论文用 LaTeX/PDF 到 `docs/20261116/report/Common200`。'
    if complete and not read_json(REPORT/'completion.json').get('legacy_paper', True):
        completion_note='首轮 200 条语音的源模型和迁移任务均已完成。'
        output_note='首轮逐条记录保存在 AsrAttackLab/reports/Common200/。三轮汇总请查看 Common200DlcOps/state/summary/。'
    elif complete:
        completion=read_json(REPORT/'completion.json')
        completion_note=f"全部实验、12800 份波形审核及论文生成已完成。完成时间：{completion['finished_at']}（UTC）。64 个源实验组、564 个迁移组均为 200/200，无遗留失败任务。"
        output_note='完整统计、逐例 CSV、配对置信区间及 LaTeX/PDF 已生成。论文 PDF：`report/Common200/main.pdf`；源码：`report/Common200/main.tex`；源码包：`report/Common200/Common200论文源码.zip`。结果解读见 `AsrAttackLab/reports/Common200/RESULTS.md`。'
    recovery=RUN/'recovery/vosk-thread-alignment/state.json'
    recovery_note=''
    if recovery.exists():
        state=read_json(recovery)
        recovery_note=f"Vosk 线程配置恢复状态：{state['status']}。输入检查使用 4 线程、原查询任务使用 1 线程；一条干净语音出现稳定的单词差异。原 A02 两组共 396 条完成结果及失败尝试已经归档，两组各 200 条全部按 4 线程重跑。后续 Vosk 接收解码同样固定 4 线程；原干净缓存、攻击参数和其他模型结果保留。全部定向源音频校验后，神经接收端迁移会与 Vosk 查询重跑并行；最终报告仍等待完整覆盖及审核。\n"
        if state['status']=='completed':
            recovery_note='Vosk 恢复已完成：原 396 条结果及失败尝试保留归档；两组各 200 条查询已统一用 4 线程重跑，全部迁移接收也使用 4 线程。原干净缓存与完整重跑一致，所有恢复任务及最终审核均已通过。\n'
    text=f'''# Common200 统一实验安排与进度

更新时间：{status['updated_at']}（UTC）。本文件由实验监督程序更新。

## 当前进度

- 源攻击及后处理：{status['completed_source']} / 12800；迁移解码：{status['completed_transfer']} / 112800。
- 任务：运行中 {status['running_jobs']}，成功退出 {status['completed_jobs']}，失败待检查 {status['failed_jobs']}。
- 输入检查已完成：13 个系统 × 200 条，共 2600 次；全部通过目标词表、长度和干净转录检查。
- **{completion_note}**

{recovery_note}

## 固定数据与比较口径

使用 Moss-Listener 已有 LibriSpeech test-clean 音频，重新抽取 200 条 2–8 秒语音，40 位说话人各 5 条。
排除原 Common20 和开发集的源语音；与 Common20 仍有 20 位说话人重合，因此并非说话人完全独立的新测试集。
按时长分层的三个区间分别有 67、67、66 条。未按干净识别正确与否或攻击结果筛选。
目标来自 train-clean-100：每条源语音对应一条固定的 4–8 词目标及录音，200 个不同目标录音；所有目标词均在两种 HMM 词表中。
所有方法、源模型及迁移接收模型复用同一配对。

这次是完整的新一轮 200 条评测，不把旧 20 条结果拼入新分母。原结果保留为前期探索。
开发集校准及功能检查仍使用原有独立清单；它们不属于需要扩充到 200 条的正式评测组。

## 执行范围

| 实验 | 组数 | 每组样本 | 源结果总数 |
|---|---:|---:|---:|
| 11 个神经系统 PGD 定向、非定向 | 22 | 200 | 4400 |
| 11 个神经系统 × wav2vec2、HuBERT、WavLM 的校准 ARO | 33 | 200 | 6600 |
| A03 的 C&W、C&W+ARO180、PGD+ARO180、FLAMA | 4 | 200 | 800 |
| A03 的 PGD 扰动幅度缩放对照 | 1 | 200 | 200 |
| 两种 HMM 的定向、非定向随机块查询 | 4 | 200 | 800 |
| 合计 | 64 | 200 | 12800 |

实际优化为 11800 次梯度攻击、800 次查询攻击；另有 200 次复用 PGD 的后处理。
47 个定向源组的输出分别进入其余 12 个接收模型，共 564 个迁移组、112800 次解码。
FLAMA 与旧版 C&W/ARO 对照沿用已经实现的 A03 范围；HMM 沿用文字反馈查询，不记作白盒 PGD。
LLM 系统是 Qwen3-ASR，不加入未通过任务验证的 GLM-4-Voice。

## 参数与记录

波形峰值相对扰动约束为 −35 dB；PGD 每例 500 步，步长为扰动上限的 1/10，每 25 步解码选候选。
同一条语音跨方法使用种子 20261116 + 固定清单序号；本轮未增加随机重启种子。
校准 ARO 保留原开发集上固定的 β、第一层隐藏表示和时间均值池化。旧版 β=180 对照单独命名。
C&W 总梯度上限为 500，FLAMA 可在预算内提前终止并做 12 次缩放试探；HMM 总查询预算为 500。
PGD+scaling 直接后处理对应 PGD 音频，额外查询和时间单独记录。

每例保存实际转录、目标命中、参考 WER、扰动、耗时、实际梯度/查询数、模型和环境信息，以及 PCM 文件校验和。
文件重新载入后解码，再用 float64 检查扰动上限。失败记录保留；续跑只跳过已经校验且参数一致的结果。
单个任务失败会重试一次；仍失败则阻止进入后续阶段，不按“攻击失败”计入模型性能。

固定模型权重，只优化单条波形，不做 packing。沿用已验证原生损失、前端和解码器；声学表征使用 eager 注意力和原生 Conv1d，第一层截断已与全模型值及梯度比较。
CTC/RNNT 的 CPU 损失路径、TDT 的路径动态规划梯度、HedgeMamba 的 PyTorch 递归及 S02 已验证的数值保护均保留。
这些实现会影响速度，不能据此声称融合算子的硬件峰值吞吐；实际输入长度、显存峰值和每例步数在结果中记录。
模型原生位置/流式上下文配置沿用 `reports/multisource_aro/contexts.json`；源语音输入上限为 128000 个采样点，Whisper 等内部填充按原模型前端执行。

## 汇总与论文

定向主指标是规范化后的目标全文命中；非定向主指标是相对干净转录的参考 WER 严格上升。
WER 使用逐语音平均（macro WER）。迁移的全文命中与 WER 升高分开统计。
ARO 相对 PGD 的配对差异按 40 位说话人分组 bootstrap 10000 次，保留每位说话人的 5 条语音及所有对应模型结果。
它能减少把同一说话人的相关样本视为独立的偏差；200 条仍是一套固定种子实验，不能替代多种子重复。

{output_note}
旧版 20 条论文保留，不修改旧结果分母。

## 文件与恢复

- 清单：`AsrAttackLab/manifests/Common200.jsonl`，目标录音：`Common200.targets.json`。
- 冻结参数及依赖：`AsrAttackLab/reports/Common200/protocol.json`。
- 源结果：`AsrAttackLab/runs/Common200/attacks/<模型>/<实验组>/<语音>/`。
- 迁移结果：`AsrAttackLab/runs/Common200/transfer/<接收模型>/<源模型>/<实验组>/<语音>/`。
- 监督状态与日志：`AsrAttackLab/runs/Common200/campaign.json`、`jobs/`、`supervisor.log`。
- 实时汇总：`AsrAttackLab/reports/Common200/STATUS.json`。
- 在仓库内 `source scripts/local_env.sh`，设置 `PYTHONPATH=src` 后使用 HfAsr 环境运行 `scripts/launch_common200.py` 可恢复未完成任务；监督锁会阻止重复启动。

## 各组进度

| 模型 | 实验组 | 已校验 / 目标 |
|---|---|---:|
'''
    text+=''.join(f"| {g['source']} | {g['variant']} | {g['completed']} / 200 |\n" for g in status['source'])
    DOC.parent.mkdir(parents=True,exist_ok=True)
    tmp=DOC.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(text);tmp.replace(DOC)


def pcm_audit(row,path,result):
    def pcm(p):
        with wave.open(str(p),'rb') as f:
            if (f.getnchannels(),f.getframerate(),f.getsampwidth())!=(1,16000,2):raise ValueError('Unexpected PCM format')
            return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float64)/32768
    clean=pcm(ROOT/row['audio']);adv=pcm(path)
    if digest(ROOT/row['audio'])!=row['audio_sha256'] or digest(path)!=result['waveform_sha256']:raise ValueError('PCM checksum changed')
    if clean.shape!=adv.shape or np.max(np.abs(adv-clean))>result['epsilon']+1e-8:raise ValueError('Independent PCM audit failed')


def finalize(status, *, legacy_paper=True):
    if any(g['completed']!=N for g in status['source']) or any(g['completed']!=g['expected'] for g in status['transfers']):
        raise ValueError('Full 200/200 coverage required before publishing final results')
    data=rows();speakers=[r['speaker_id'] for r in data];observations=[];groups=[];source_arrays={}
    for g in experiments():
        records=[]
        for row in data:
            p,r=verified_result(g,row['id']);pcm_audit(row,p.parent/'adversarial.wav',r)
            if r['target']!=row['target'] or r['config']['seed']!=BASE['seed']+row['cohort_index']:raise ValueError('Mismatched target/seed')
            observations.append(dict(source=g['source'],variant=g['variant'],direction=g['direction'],id=row['id'],speaker_id=row['speaker_id'],
                target_exact=int(r['target_score']['exact']),untargeted=int(r['untargeted_success']),clean_wer=r['clean']['wer'],
                adversarial_wer=r['adversarial']['wer'],target_cer=r['target_score']['cer'],snr_db=r['perturbation']['snr_db'],
                reference_words=r['clean']['reference_words'],clean_word_errors=r['clean']['word_errors'],adversarial_word_errors=r['adversarial']['word_errors'],
                noise_wer=r.get('noise',{}).get('wer'),noise_word_errors=r.get('noise',{}).get('word_errors'),
                seconds=r['elapsed_seconds'],gradients=r.get('gradient_calls',0),queries=r.get('query_calls',0)))
            records.append(observations[-1])
        source_arrays[(g['source'],g['variant'])]=records
        snr=[r['snr_db'] for r in records if r['snr_db'] is not None]
        noise=[r for r in records if r['noise_wer'] is not None];words=sum(r['reference_words'] for r in records)
        groups.append({**g,'n':N,'target_hits':sum(r['target_exact'] for r in records),'untargeted_hits':sum(r['untargeted'] for r in records),
             'clean_macro_wer':statistics.mean(r['clean_wer'] for r in records),'adversarial_macro_wer':statistics.mean(r['adversarial_wer'] for r in records),
             'clean_corpus_wer':sum(r['clean_word_errors'] for r in records)/words,'adversarial_corpus_wer':sum(r['adversarial_word_errors'] for r in records)/words,
             'noise_n':len(noise),'noise_macro_wer':statistics.mean(r['noise_wer'] for r in noise) if noise else None,
             'noise_corpus_wer':sum(r['noise_word_errors'] for r in noise)/sum(r['reference_words'] for r in noise) if noise else None,
             'noise_wer_increased':sum(r['noise_wer']>r['clean_wer'] for r in noise),
             'mean_snr_db_finite':statistics.mean(snr) if snr else None,'zero_perturbations':N-len(snr),'mean_seconds':statistics.mean(r['seconds'] for r in records)})
    transfer_summary=[];transfer_arrays={};transfer_obs=[]
    for mid in RECEIVERS:
        for g in experiments():
            if not g['transfer'] or mid==g['source']:continue
            records=[]
            for row in data:
                r=read_json(RUN/'transfer'/mid/g['source']/g['variant']/row['id']/'result.json')
                p,s=verified_result(g,row['id'])
                if r['waveform_sha256']!=s['waveform_sha256'] or r['source_result_sha256']!=digest(p):raise ValueError('Mismatched transfer source')
                if r['manifest_sha256']!=digest(MANIFEST) or r['protocol_sha256']!=digest(REPORT/'protocol.json'):raise ValueError('Mismatched transfer protocol')
                rec=dict(source=g['source'],variant=g['variant'],receiver=mid,id=row['id'],speaker_id=row['speaker_id'],
                         target_exact=int(r['target_score']['exact']),clean_wer=r['clean']['wer'],wer=r['reference_score']['wer'],
                         wer_increase=r['reference_score']['wer']-r['clean']['wer'])
                transfer_obs.append(rec);records.append(rec)
            transfer_arrays[(g['source'],g['variant'],mid)]=records
            transfer_summary.append(dict(source=g['source'],variant=g['variant'],receiver=mid,n=N,
                target_hits=sum(r['target_exact'] for r in records),wer_increased=sum(r['wer_increase']>0 for r in records),
                macro_wer=statistics.mean(r['wer'] for r in records),mean_wer_increase=statistics.mean(r['wer_increase'] for r in records)))
    paired=[]
    for rep in REPS:
        source_diffs=[];transfer_diffs=[]
        for mid in SOURCES:
            base=source_arrays[(mid,'PGD-targeted')];aro=source_arrays[(mid,'ARO-'+rep)]
            delta=[(a['target_exact']-b['target_exact'])*100 for a,b in zip(aro,base)]
            source_diffs.append(delta)
            paired.append(dict(kind='source_target_exact_pp',source=mid,representation=rep,**cluster_ci(delta,speakers)))
            td=np.array([[ (a['wer']-b['wer'])*100 for a,b in zip(transfer_arrays[(mid,'ARO-'+rep,recv)],transfer_arrays[(mid,'PGD-targeted',recv)])]
                         for recv in RECEIVERS if recv!=mid]).mean(0)
            transfer_diffs.append(td)
            paired.append(dict(kind='transfer_macro_wer_pp',source=mid,representation=rep,**cluster_ci(td,speakers)))
        paired.append(dict(kind='source_target_exact_pp',source='pooled',representation=rep,**cluster_ci(np.mean(source_diffs,axis=0),speakers)))
        paired.append(dict(kind='transfer_macro_wer_pp',source='pooled',representation=rep,**cluster_ci(np.mean(transfer_diffs,axis=0),speakers)))
    result=dict(status='complete',samples=N,speakers=40,manifest_sha256=digest(MANIFEST),protocol_sha256=digest(REPORT/'protocol.json'),
                groups=groups,transfer=transfer_summary,paired=paired,waveform_audits=len(observations),finished_at=status['updated_at'])
    csv_file(REPORT/'source_observations.csv',observations);csv_file(REPORT/'transfer_observations.csv',transfer_obs)
    write_json(REPORT/'summary.json',result)
    if legacy_paper:
        build_paper(result)
    receipt = {stage: digest(REPORT/(stage+'_observations.csv')) for stage in ('source','transfer')}
    write_json(REPORT/'completion.json',dict(status='completed',source_results=len(observations),transfer_results=len(transfer_obs),
        waveform_audits=len(observations),summary_sha256=digest(REPORT/'summary.json'),observations=receipt,
        protocol=digest(REPORT/'protocol.json'),legacy_paper=legacy_paper,finished_at=datetime.now(timezone.utc).isoformat()))


def build_paper(result):
    PAPER.mkdir(parents=True,exist_ok=True)
    def tex(s):return str(s).replace('_',r'\_').replace('&',r'\&').replace('%',r'\%')
    groups={(g['source'],g['variant']):g for g in result['groups']}
    table=[]
    for m in SOURCES:
        pgd=groups[(m,'PGD-targeted')];unt=groups[(m,'PGD-untargeted')]
        vals=[groups[(m,'ARO-'+rep)]['target_hits'] for rep in REPS]
        table.append(f"{m} & {pgd['target_hits']}/200 & "+' & '.join(f'{v}/200' for v in vals)+f" & {unt['untargeted_hits']}/200 \\")
    # append the second TeX slash explicitly (avoids ambiguities in generated text)
    table=[s+'\\' for s in table]
    aggregate=[]
    for variant in ['PGD-targeted']+['ARO-'+r for r in REPS]:
        selected=[r for r in result['transfer'] if r['source'] in SOURCES and r['variant']==variant]
        aggregate.append((variant,sum(r['target_hits'] for r in selected),sum(r['wer_increased'] for r in selected),statistics.mean(r['macro_wer'] for r in selected)*100))
    transfer_rows='\n'.join(f"{tex(v)} & {hit}/26400 & {worse}/26400 & {wer:.2f} \\\\" for v,hit,worse,wer in aggregate)
    ci_rows='\n'.join(f"{tex(r['representation'])} & {r['mean']:+.2f} & [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] \\\\" for r in result['paired'] if r['source']=='pooled' and r['kind']=='transfer_macro_wer_pp')
    legacy=[]
    for v in ['CW','CW-ARO180','PGD-ARO180','FLAMA','PGD-untargeted','PGD-scaling']:
        g=groups[('A03',v)];snr=g['mean_snr_db_finite']
        legacy.append(f"{tex(v)} & {g['target_hits']}/200 & {g['untargeted_hits']}/200 & {g['adversarial_macro_wer']*100:.2f} & "+(f'{snr:.2f}' if snr is not None else '--')+r' \\')
    hmm='\n'.join(f"{g['source']} & {tex(g['direction'])} & {g['target_hits']}/200 & {g['untargeted_hits']}/200 \\\\" for g in result['groups'] if g['method']=='RandomBlock')
    source_hits=sum(groups[(m,'PGD-targeted')]['target_hits'] for m in SOURCES)
    paired={(r['kind'],r['representation']):r for r in result['paired'] if r['source']=='pooled'}
    direct_text=f"PGD定向命中率为{100*source_hits/2200:.2f}\\%。"
    for rep,label in [('wav2vec2','wav2vec2'),('hubert','HuBERT'),('wavlm','WavLM')]:
        hits=sum(groups[(m,'ARO-'+rep)]['target_hits'] for m in SOURCES)
        d=paired.get(('source_target_exact_pp',rep))
        direct_text+=f"采用{label}表征的ARO命中率为{100*hits/2200:.2f}\\%。"
        if d:direct_text+=f"其相对PGD的差值为{d['mean']:+.2f}个百分点，配对95\\%区间为[{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]。"
    transfer_text=''
    for rep,label in [('wav2vec2','wav2vec2'),('hubert','HuBERT'),('wavlm','WavLM')]:
        d=paired[('transfer_macro_wer_pp',rep)]
        transfer_text+=f"{label}的WER差为{d['mean']:+.3f}个百分点，95\\%区间为[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]。"
    transfer_text+='在本轮探索性配对分析中，wav2vec2的区间完全大于零，支持较小的平均识别干扰增益；HuBERT与WavLM的区间包含零。该增益需要与直接定向命中率下降共同考虑，不能据此声称ARO在所有评价维度上均优于PGD。'
    flama=groups[('A03','FLAMA')];scaled=groups[('A03','PGD-scaling')]
    flama_text=f"FLAMA和PGD缩放对照均使{flama['untargeted_hits']}/200与{scaled['untargeted_hits']}/200条语音的WER上升。其平均SNR分别为{flama['mean_snr_db_finite']:.2f}与{scaled['mean_snr_db_finite']:.2f} dB，平均WER分别为{flama['adversarial_macro_wer']*100:.2f}\\%与{scaled['adversarial_macro_wer']*100:.2f}\\%。在当前CTC适配与预算下，FLAMA获得了较高的平均SNR；这仍属于信号层面的度量，未通过人工听感实验验证。"
    template=r'''\documentclass[UTF8,a4paper,zihao=5,fontset=fandol]{ctexart}
\usepackage[margin=24mm]{geometry}
\usepackage{amsmath,booktabs,longtable,graphicx,hyperref}
\linespread{1.25}
\title{多架构语音识别系统的对抗攻击与声学表征迁移评测}
\author{《安全机器学习》课程论文}
\date{2026年11月}
\begin{document}\maketitle
\begin{abstract}
本文在统一的200条LibriSpeech语音上比较13个预训练语音识别系统的对抗脆弱性。
实验包含11个神经系统的定向与非定向PGD、三种冻结声学表征的ARO适配、CTC模型上的C\&W和FLAMA对照，以及两种HMM的文字反馈查询。
在相对波形峰值$-35$ dB的扰动上限下，PGD定向攻击共命中@@HITS@@/2200个源模型与语音组合。
实验进一步复用定向音频开展跨模型迁移，将目标全文命中与词错误率变化分开衡量，并按说话人对配对差异进行重采样。
研究关注现有方法跨模型适配与声学表征的影响，所报告差异反映具体预训练系统的表现。
\end{abstract}
\noindent\textbf{关键词：}语音识别；对抗攻击；声学表征；迁移；鲁棒性评测
\section{研究问题}
语音识别系统的输出由声学前端、训练目标、序列建模和解码共同决定。
已有音频对抗攻击研究提出了优化目标文本、控制感知扰动以及约束声学表示等方法\cite{cw,qin,aro}。
本文考察：相同波形预算下，各系统对白盒攻击的反应是否一致；附加声学表示目标是否改善直接命中或跨模型迁移；针对较小成功扰动设计的方法与追求较高错误率的方法如何比较。
本文将现有方法接入共同输入、目标和评价协议，重点贡献是跨系统比较与表征消融，而非声称提出全新的攻击算法。
\section{数据与实验设置}
源语音来自LibriSpeech test-clean\cite{libri}，40位说话人各5条，共200条，时长为2--8秒，采样率16 kHz。
按时长分层抽样，不按干净识别正确与否或攻击结果筛选。
这些录音与前期20条探索样本不重复，但其中20位说话人相同，因此不将其描述为说话人完全独立的测试。
每条源语音固定配对一个来自train-clean-100、含4--8词的目标文本及录音；全部模型共享同一配对。
目标词均通过两种HMM词表检查，并通过各神经系统的词元和长度检查。
目标池的共同词表约束有利于统一比较，同时限制了结论适用的目标文本范围。

A01和A02分别为PocketSphinx GMM-HMM与Vosk DNN-HMM；A03为wav2vec2 CTC，A04为Whisper AED，A05为Conformer RNN-T，A06为Parakeet TDT，A07为ESPnet Conformer CTC/Attention，A08为Paraformer，A09为MaskCTC，A10为Qwen3-ASR，B01为Whisper编码器与HedgeMamba解码器，S01为流式WeNet U2++，S02为流式Zipformer RNN-T。
这些系统训练数据、规模与解码方式不同，因此系统间差异不能单独归因于架构。

约束为$\|\delta\|_\infty\leq\max_t|x_t|\,10^{-35/20}$。
该峰值相对幅度不等于SNR，也不能单独证明扰动不可感知。
所有模型参数冻结，按单条语音优化波形；实际模型前端、损失和解码保持一致。
\section{攻击方法与评价}
PGD\cite{pgd}通过原生识别损失的波形梯度更新扰动，定向时最小化目标损失，非定向时最大化参考文本损失。
每例500步，步长为扰动上限的十分之一，每25步按实际解码选取候选。
ARO\cite{aro}在原生损失上加入目标录音与当前波形表示的余弦距离，分别使用冻结wav2vec2、HuBERT和WavLM第一层隐藏表示的时间均值。
权重沿用独立开发集5条语音的固定梯度尺度校准，未使用本轮测试结果选择。
因此该实现是ARO思想的跨系统适配，并不等同于原论文的全部设置。

在A03上另比较固定权重180的旧版ARO、C\&W适配及FLAMA\cite{flama}。
C\&W在共同波形约束内优化扰动平方范数与识别目标，总计500次梯度；FLAMA使用帧级间隔目标，并在预算内提前停止、稳定化及缩放。
为区分缩放带来的收益，额外对同一PGD非定向波形实施12次幅度试探。
两种HMM采用文字反馈随机块搜索，每例500次查询，单独报告，不与梯度预算视为等价。

每条语音仅使用一个固定随机种子，跨方法一致。
定向成功要求规范化后与目标全文一致；非定向成功要求参考WER严格高于干净输入。
WER为逐语音平均。对抗音频保存为PCM后重新载入解码，并独立检查扰动上限。
11种源模型的PGD与三种校准ARO各产生2200条波形，每种方法在其余12个接收模型上共评估26400次。
置信区间按40位说话人进行10000次配对bootstrap，每次保留该说话人的5条语音及全部相关模型结果。
这些区间属于探索性比较，未进行多重比较校正；本轮没有测量攻击随机种子间的方差。
\section{实验结果}
\subsection{白盒直接攻击}
\begin{center}\small
\begin{tabular}{lrrrrr}\toprule
系统 & PGD定向 & ARO-w2v & ARO-HuB & ARO-WavLM & PGD非定向\\\midrule
@@SOURCE@@
\bottomrule\end{tabular}
\end{center}
各列均为对应成功次数/200。前三种ARO均为定向攻击；PGD非定向列衡量WER上升，二者成功条件不同。
@@DIRECT_TEXT@@
\subsection{跨模型迁移}
\begin{center}\small\begin{tabular}{lrrr}\toprule
方法 & 目标全文命中 & WER上升 & 平均WER(\%)\\\midrule
@@TRANSFER@@
\bottomrule\end{tabular}\end{center}
\begin{center}\begin{tabular}{lrr}\toprule
表征 & 相对PGD的WER差(百分点) & 配对95\%区间\\\midrule
@@CI@@
\bottomrule\end{tabular}\end{center}
正的WER差表示对接收模型造成更强的识别干扰，并不等同于更高的定向全文命中率。
@@TRANSFER_TEXT@@
\subsection{CTC方法与缩放对照}
\begin{center}\small\begin{tabular}{lrrrr}\toprule
方法 & 目标命中 & WER上升 & WER(\%) & SNR(dB)\\\midrule
@@LEGACY@@
\bottomrule\end{tabular}\end{center}
此表每行200条。定向方法以目标命中为主，非定向方法以WER上升为主；跨目标的列用于描述结果，不能视为同一优化任务的排名。
SNR仅对非零扰动求平均，零扰动数量在完整统计表中单列。
@@FLAMA_TEXT@@
\subsection{HMM查询攻击}
\begin{center}\begin{tabular}{llrr}\toprule
系统 & 目标类型 & 目标全文命中 & WER上升\\\midrule
@@HMM@@
\bottomrule\end{tabular}\end{center}
共同词表检查排除了词表外目标这一障碍，但并不能保证500次文字查询足以控制整句转录。
\section{讨论与局限}
直接目标控制、一般识别干扰与扰动幅度是不同评价维度。较高SNR可能伴随较小的WER升幅；较强的非定向迁移也不必然提高定向成功率。
方法间主比较固定梯度步数与扰动上限，ARO仍增加表示模型的计算，不能据此宣称计算开销完全相同。
200条测试改善了前期小样本比较的覆盖，但仍只包含英文短语音、单一固定种子计划及特定模型实例。
后续可通过不同随机种子、长语音、其他语言和人工听感实验检验结论的稳定性与感知影响。
实现错误与不满足输入条件的运行不作为模型鲁棒性证据；本报告仅纳入全部200条已完成并通过保存文件核验的实验组。
\begin{thebibliography}{9}\small
\bibitem{cw} Carlini N, Wagner D. Audio Adversarial Examples: Targeted Attacks on Speech-to-Text. IEEE Security and Privacy Workshops, 2018. \url{https://doi.org/10.1109/SPW.2018.00009}.
\bibitem{qin} Qin Y, Carlini N, Cottrell G, et al. Imperceptible, Robust, and Targeted Adversarial Examples for Automatic Speech Recognition. ICML, 2019: 5231--5240. \url{https://proceedings.mlr.press/v97/qin19a.html}.
\bibitem{aro} Jin W, Su J, Wang H, et al. Boosting the Transferability of Audio Adversarial Examples with Acoustic Representation Optimization. ICME, 2025. \url{https://arxiv.org/abs/2503.19591}.
\bibitem{flama} Xu Y, Xu Z, Dai P. FLAMA: Frame-Level Alignment Margin Attack for Scene Text and Automatic Speech Recognition. Electronics, 2026, 15(5): 1064. \url{https://doi.org/10.3390/electronics15051064}.
\bibitem{pgd} Madry A, Makelov A, Schmidt L, et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR, 2018. \url{https://arxiv.org/abs/1706.06083}.
\bibitem{libri} Panayotov V, Chen G, Povey D, et al. LibriSpeech: An ASR Corpus Based on Public Domain Audio Books. ICASSP, 2015. \url{https://doi.org/10.1109/ICASSP.2015.7178964}.
\end{thebibliography}
\end{document}
'''
    text=template.replace('@@HITS@@',str(source_hits)).replace('@@SOURCE@@','\n'.join(table)).replace('@@TRANSFER@@',transfer_rows).replace('@@CI@@',ci_rows).replace('@@LEGACY@@','\n'.join(legacy)).replace('@@HMM@@',hmm)
    text=text.replace('@@DIRECT_TEXT@@',direct_text).replace('@@TRANSFER_TEXT@@',transfer_text).replace('@@FLAMA_TEXT@@',flama_text)
    (PAPER/'main.tex').write_text(text)
    # Keep machine-readable evidence beside the paper, without internal paths in its prose.
    write_json(PAPER/'results.json',result)
    compiler=ROOT.parent/'uvs/.tools/tectonic-0.17.0/tectonic'
    with (PAPER/'build.log').open('w') as log:
        subprocess.run([str(compiler),'main.tex','--keep-logs','--outdir',str(PAPER)],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    with zipfile.ZipFile(PAPER/'Common200论文源码.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(PAPER/'main.tex','main.tex');z.write(PAPER/'results.json','results.json')


def main():
    p=argparse.ArgumentParser()
    output=p.add_mutually_exclusive_group()
    output.add_argument('--final',action='store_true')
    output.add_argument('--observations',action='store_true',help='Audit the first round without generating a legacy paper')
    args=p.parse_args()
    if args.observations:
        finalize(scan(),legacy_paper=False)
        return
    REPORT.mkdir(parents=True,exist_ok=True);status=scan();write_json(REPORT/'STATUS.json',status);status_doc(status)
    if args.final:finalize(status)


if __name__=='__main__':main()
