"""Independent PCM audit, fixed-model speaker-paired statistics and study tables."""
import csv
import json
import math
from pathlib import Path
import statistics
import wave

import numpy as np

from asr_attack_lab.io import ROOT, digest, read_jsonl, write_json

OUT=ROOT/'reports/multisource_aro'
RUN=ROOT/'runs/multisource_aro'
VARIANTS=['PGD','wav2vec2','hubert','wavlm']


def pcm(path):
    with wave.open(str(path),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float64)/32768


def aggregate(items):
    snrs=[x['snr_db'] for x in items if x['snr_db'] is not None]
    return dict(n=len(items),target_hits=sum(x['target_exact'] for x in items),
        target_rate=statistics.mean(x['target_exact'] for x in items),
        reference_wer_macro=statistics.mean(x['reference_wer'] for x in items),
        clean_wer_macro=statistics.mean(x['clean_wer'] for x in items),
        wer_worse=sum(x['reference_wer']>x['clean_wer'] for x in items),
        target_cer_macro=statistics.mean(x['target_cer'] for x in items),
        snr_mean_nonzero=statistics.mean(snrs) if snrs else None)


def paired(items,variant,metric):
    base={(x['source'],x['receiver'],x['id']):x for x in items if x['variant']=='PGD'}
    candidate={(x['source'],x['receiver'],x['id']):x for x in items if x['variant']==variant}
    assert base.keys()==candidate.keys()
    speakers={}
    for k,b in base.items():speakers.setdefault(b['speaker_id'],[]).append(float(candidate[k][metric])-float(b[metric]))
    assert len(speakers)==20
    values=np.array([np.mean(speakers[s]) for s in sorted(speakers)])
    rng=np.random.default_rng(20261122)
    bootstrap=values[rng.integers(0,20,(10000,20))].mean(axis=1)
    return dict(delta=float(values.mean()),bootstrap95=np.quantile(bootstrap,[.025,.975]).tolist(),
                speaker_clusters=20,scope='fixed source/receiver panel; exploratory, no multiplicity correction')


def main():
    protocol=json.loads((OUT/'protocol.json').read_text());sources=protocol['sources']
    rows=read_jsonl(ROOT/protocol['manifest']);assert len(rows)==20
    specs={m['id']:m for m in json.loads((ROOT/'configs/models.json').read_text())}
    observations=[];audits=[];timings=[];calibrations=[]
    for mid in sources:
        for variant in VARIANTS:
            if variant!='PGD':
                run=RUN/'formal'/mid/variant
                assert json.loads((run/'completion.json').read_text())['completed']==20
                config=json.loads((run/'run.json').read_text())
                calibration=json.loads((RUN/'calibration'/mid/variant/'calibration.json').read_text())
                calibrations.append(dict(source=mid,representation=variant,beta=calibration['beta'],
                    smoke_seconds=calibration['smoke_seconds'],prefix_check=calibration['representation']['prefix_check']))
            for i,r in enumerate(rows):
                if variant=='PGD':
                    record=protocol['baselines'][mid]['samples'][i]
                    p=ROOT/record['result'];assert digest(p)==record['result_sha256']
                else:
                    p=RUN/'formal'/mid/variant/r['id']/'targeted/result.json'
                    assert digest(p)==json.loads(p.with_name('verified.json').read_text())['result_sha256']
                d=json.loads(p.read_text());wav=p.with_name('adversarial.wav')
                clean=pcm(ROOT/r['audio']);adv=pcm(wav);assert clean.shape==adv.shape
                delta=adv-clean;linf=float(np.abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)))
                assert linf<=d['epsilon']+1e-12,(mid,variant,r['id'],linf,d['epsilon'])
                assert abs(linf-d['perturbation']['linf'])<1e-7
                assert abs(rms-d['perturbation']['rms'])<1e-7
                snr=None if rms==0 else float(10*np.log10(np.mean(clean**2)/np.mean(delta**2)))
                assert snr is None or abs(snr-d['perturbation']['snr_db'])<1e-3
                if variant!='PGD':
                    assert digest(wav)==d['waveform_sha256'] and d['native_clean_matches_baseline']
                    assert d['source_forward_backward_steps']==d['representation_forward_backward_steps']==500
                    timings.append(dict(source=mid,variant=variant,id=r['id'],seconds=d['elapsed_seconds'],
                        duration_seconds=len(clean)/16000,peak_allocated_bytes=d['peak_memory_allocated_bytes']))
                audits.append(dict(source=mid,variant=variant,id=r['id'],samples=len(clean),
                                   waveform_sha256=digest(wav),linf=linf,epsilon=d['epsilon'],passed=True))
                observations.append(dict(kind='source',source=mid,receiver=mid,variant=variant,id=r['id'],
                    speaker_id=r['speaker_id'],target_exact=d['target_score']['exact'],target_cer=d['target_score']['cer'],
                    clean_wer=d['clean']['wer'],reference_wer=d['adversarial']['wer'],snr_db=snr))
    for mid in sources:
        for variant in VARIANTS:
            for receiver in protocol['receivers']:
                if mid==receiver:continue
                items=read_jsonl(RUN/'transfer'/mid/variant/f'{receiver}.jsonl')
                assert len(items)==20 and {x['id'] for x in items}=={x['id'] for x in rows}
                for d in items:
                    assert d['manifest_sha256']==protocol['manifest_sha256']
                    assert digest(ROOT/d['source_result'])==d['source_result_sha256']
                    assert digest((ROOT/d['source_result']).with_name('adversarial.wav'))==d['waveform_sha256']
                    observations.append(dict(kind='transfer',source=mid,receiver=receiver,variant=variant,id=d['id'],
                        speaker_id=d['speaker_id'],target_exact=d['target_score']['exact'],target_cer=d['target_score']['cer'],
                        clean_wer=d['clean']['wer'],reference_wer=d['reference_score']['wer'],snr_db=d['perturbation']['snr_db']))
    groups=[];comparisons=[]
    for kind in ['source','transfer']:
        panel=[x for x in observations if x['kind']==kind]
        for variant in VARIANTS:
            groups.append(dict(kind=kind,variant=variant,**aggregate([x for x in panel if x['variant']==variant])))
        for variant in VARIANTS[1:]:
            for metric in ['target_exact','reference_wer','target_cer']:
                comparisons.append(dict(kind=kind,variant=variant,metric=metric,**paired(panel,variant,metric)))
    source_table=[];receiver_table=[]
    for mid in sources:
        for variant in VARIANTS:
            source_table.append(dict(source=mid,variant=variant,**aggregate([x for x in observations if x['kind']=='source' and x['source']==mid and x['variant']==variant])))
    for mid in protocol['receivers']:
        for variant in VARIANTS:
            receiver_table.append(dict(receiver=mid,variant=variant,**aggregate([x for x in observations if x['kind']=='transfer' and x['receiver']==mid and x['variant']==variant])))
    write_json(OUT/'waveform_audit.json',dict(completed=len(audits),failed=0,arithmetic='independent float64 from PCM16',rows=audits))
    write_json(OUT/'summary.json',dict(new_optimizations=660,reused_baselines=220,transfer_decodes=10560,
        source_forward_backward_steps=330000,representation_forward_backward_steps=330000,
        target_representation_forwards=660,calibration_separate=True,groups=groups,paired=comparisons,
        source_table=source_table,receiver_table=receiver_table,calibrations=calibrations,timings=timings))
    with (OUT/'observations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(observations[0]));w.writeheader();w.writerows(observations)
    lines=['# 多源模型与声学表征实验结果','',
        '本轮实际完成 660 次新增 PGD＋ARO 定向优化，复用 220 次既有 PGD 基线，并完成 10,560 次跨模型对抗音频解码。880 个源模型输出通过独立 PCM16 扰动检查。',
        '', '11 个神经 ASR 源模型均使用其原生损失；两个 HMM 仅作为迁移接收端。三种表征的权重由独立开发集梯度范数按预定规则确定。所有正式实验使用原 Common20、500 步和 −35 dB 峰值相对扰动约束。',
        '', '## 主要观察','',
        '在本轮固定模型面板上，Wav2Vec2 表征对应的 ARO 增强了非定向迁移效果，但没有改善整体定向攻击命中率。以下将完整命中、识别错误和计算开销分别讨论。',
        '', '## 整体结果','',
        '| 评测 | 方法/表征 | 目标句命中 | WER 升高 | 平均参考 WER | 平均目标 CER |',
        '|---|---|---:|---:|---:|---:|']
    for g in groups:
        label='PGD' if g['variant']=='PGD' else 'PGD＋ARO / '+g['variant']
        lines.append(f"| {g['kind']} | {label} | {g['target_hits']}/{g['n']} | {g['wer_worse']}/{g['n']} | {g['reference_wer_macro']:.2%} | {g['target_cer_macro']:.2%} |")
    by={(g['kind'],g['variant']):g for g in groups}
    p,a=by['transfer','PGD'],by['transfer','wav2vec2']
    change=next(c for c in comparisons if c['kind']=='transfer' and c['variant']=='wav2vec2' and c['metric']=='reference_wer')
    lo,hi=change['bootstrap95']
    lines+=['',f"Wav2Vec2 表征使迁移参考 WER 从 {p['reference_wer_macro']:.2%} 增至 {a['reference_wer_macro']:.2%}，增加 {100*change['delta']:.2f} 个百分点；按说话人分组的配对 bootstrap 95% 区间为 [{100*lo:.2f}, {100*hi:.2f}] 个百分点。识别变差的样本对从 {p['wer_worse']}/{p['n']} 增至 {a['wer_worse']}/{a['n']}。这支持当前样本上的小幅非定向迁移收益。",'',
        f"定向迁移各组均为 0/2640。源模型定向命中总数为 PGD {by['source','PGD']['target_hits']}/220，Wav2Vec2 {by['source','wav2vec2']['target_hits']}/220，HuBERT {by['source','hubert']['target_hits']}/220，WavLM {by['source','wavlm']['target_hits']}/220。不同表征在个别模型上有所改善，但整体定向命中没有超过 PGD。",'',
        'WavLM 和 HuBERT 的迁移 WER 变化区间均跨越零；不能仅据点估计认为其收益已稳定复现。三种表征比较未做多重检验校正，且 Common20 已在前轮使用，上述统计应作为探索性证据。全零命中下的 bootstrap 差值区间退化为零，也不意味着总体成功概率已被证明为零。']
    lines+=['','参考 WER 升高表示识别错误增多，不能作为指定目标句命中的替代指标。表中的 WER/CER 是逐样本宏平均。','',
        '## 各源模型的定向命中数（每格 20 条）','',
        '| 源模型 | PGD | ＋Wav2Vec2 | ＋HuBERT | ＋WavLM |','|---|---:|---:|---:|---:|']
    for mid in sources:
        vals=[next(g for g in source_table if g['source']==mid and g['variant']==v)['target_hits'] for v in VARIANTS]
        lines.append('| '+mid+' '+specs[mid]['backbone']+' | '+' | '.join(map(str,vals))+' |')
    lines+=['','## 相对 PGD 的配对变化','',
        '以说话人为重采样单位；20 位说话人、10,000 次 bootstrap，保留每位说话人的全部模型配对。区间描述固定模型面板上的样本不确定性，多项比较作为探索性分析。',
        '', '| 评测 | 表征 | 指标 | 变化（百分点） | 95% 区间 |','|---|---|---|---:|---:|']
    for c in comparisons:
        low,high=c['bootstrap95'];lines.append(f"| {c['kind']} | {c['variant']} | {c['metric']} | {100*c['delta']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |")
    lines+=['','## 计算与解释','',
        '新增实验合计执行 330,000 次源模型前向/反向和 330,000 次表征网络前向/反向，另有 660 次目标表征计算；校准、前缀等价性检查及解码开销单列。所有模型参数冻结，优化器只更新波形，batch=1，不进行 packing。每条输入的实际长度、峰值分配显存和运行时间保存在 summary.json。',
        '', '本轮与 PGD 匹配优化步数及扰动约束，ARO 每步增加独立表征计算，因此不是等计算量比较。任务在 7 张本地 PPU 上分片运行，运行时间含实际并行争用，不据此直接断言方法更快。',
        '', '第一层前缀输出及输入梯度均与完整表征编码器核对，并通过方向导数检查。表征使用 eager attention、原生 Conv1d；源模型沿用原生算子、可微 CPU CTC/RNNT、TDT 外部 VJP 和已验证的流式梯度处理。正式输入沿用原生上下文检查，不扩大位置上限。',
        '', '这是尺度校准后的 PGD＋ARO 适配实验，区别于上一轮 A03 微调表征、beta=180 的版本。预训练数据、权重和实现环境不同，表征差异不能单独解释为网络结构的因果影响。Common20 已用于前轮实验，本轮是固定数据上的可比评测，并非全新的盲测；推广结论仍需额外保留样本确认。任何局部收益均应与整体指标及区间一起表述。',
        '', '## 文件','', '`protocol.json` 记录预定方案；`environments.json` 记录 uv 锁文件和依赖；`summary.json` 与 `observations.csv` 提供统计与逐条数据；`waveform_audit.json` 提供音频约束审计。',
        '', '方法来源：[ARO 原文](https://arxiv.org/html/2503.19591v1)。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    plot(source_table,sources,specs)
    write_json(OUT/'report_completion.json',dict(new_optimizations=660,transfer_decodes=10560,
        audited_waveforms=880,report_sha256=digest(OUT/'RESULTS.md'),reporter_sha256=digest(__file__)))
    print(json.dumps(dict(groups=groups,paired=comparisons),ensure_ascii=False,indent=2))


def plot(table,sources,specs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matrix=np.array([[next(g for g in table if g['source']==m and g['variant']==v)['target_hits'] for v in VARIANTS] for m in sources])
    fig,ax=plt.subplots(figsize=(10,6))
    image=ax.imshow(matrix,vmin=0,vmax=20,cmap='Blues',aspect='auto')
    ax.set_xticks(range(4),['PGD','PGD+ARO\nW2V2','PGD+ARO\nHuBERT','PGD+ARO\nWavLM'])
    ax.set_yticks(range(len(sources)),[m+' '+specs[m]['architecture'] for m in sources])
    for i in range(len(sources)):
        for j in range(4):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>11 else 'black')
    ax.set_title('Targeted white-box successes (out of 20 per cell)')
    fig.colorbar(image,ax=ax,label='Exact target matches');fig.tight_layout()
    fig.savefig(OUT/'source_target_success.png',dpi=200);fig.savefig(OUT/'source_target_success.pdf');plt.close(fig)


if __name__=='__main__':main()
