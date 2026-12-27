"""Record progress for the historical Common20 representation study."""
import json
import errno
from pathlib import Path
import time

from asr_attack_lab.io import ROOT, write_json

RUN=ROOT/'runs/multisource_aro'
OUT=ROOT/'reports/multisource_aro'
DOC=ROOT.parent/'docs/20261116/多源ARO与声学表征实验.md'
VARIANTS=['wav2vec2','hubert','wavlm']
SOURCES=json.loads((OUT/'protocol.json').read_text())['sources']
BASELINES=json.loads((OUT/'protocol.json').read_text())['baselines']


def save_doc(text):
    DOC.parent.mkdir(parents=True,exist_ok=True)
    tmp=DOC.with_suffix('.md.tmp');tmp.write_text(text);tmp.replace(DOC)


def active(pid):
    p=Path('/proc')/str(pid)/'cmdline'
    try:return b'formal-pipeline.sh' in p.read_bytes()
    except FileNotFoundError:return False


def read_snapshot(path, attempts=5):
    """Reopen a replaced file when the shared filesystem returns ESTALE."""
    for attempt in range(attempts):
        try:return path.read_text()
        except OSError as exc:
            if exc.errno!=errno.ESTALE or attempt==attempts-1:raise
            time.sleep(.1*(attempt+1))


def main():
    supervisor=json.loads((ROOT/'runs/campaigns/MultiSourceAro/supervisor.json').read_text())
    if DOC.exists() and '<!-- MultiSourceAro live record -->' not in DOC.read_text():
        raise ValueError('Refusing to overwrite a pre-existing unrelated document')
    while True:
        counts={m:{v:dict(completed=0,target_hits=0) for v in VARIANTS} for m in SOURCES}
        for p in (RUN/'formal').glob('*/*/*/targeted/verified.json'):
            d=json.loads(read_snapshot(p.with_name('result.json')))
            c=counts[d['source_model']][d['representation']]
            c['completed']+=1;c['target_hits']+=int(d['target_score']['exact'])
        n=sum(x['completed'] for row in counts.values() for x in row.values())
        nt=sum(sum(bool(line.strip()) for line in read_snapshot(p).splitlines())
               for p in (RUN/'transfer').glob('*/*/*.jsonl'))
        failures=[]
        for phase in ['generate','transfer']:
            for p in (ROOT/'logs/multisource_aro'/phase).glob('*.json'):
                if json.loads(read_snapshot(p)).get('status')=='failed':failures.append(p.relative_to(ROOT).as_posix())
        completed=(OUT/'report_completion.json').exists()
        state='completed' if completed else ('running' if active(supervisor['pid']) else 'stopped_before_completion')
        status=dict(state=state,updated_at=time.time(),new_optimizations=n,expected_new_optimizations=660,
            transfer_decodes=nt,expected_transfer_decodes=10560,calibrated_combinations=33,
            groups=counts,failed_jobs=failures,report_document=DOC.relative_to(ROOT.parent).as_posix())
        write_json(OUT/'STATUS.json',status)
        print(json.dumps({k:v for k,v in status.items() if k not in ['groups','failed_jobs']}),flush=True)
        if completed:
            assert n==660 and nt==10560
            save_doc('<!-- MultiSourceAro live record -->\n'+(OUT/'RESULTS.md').read_text())
            return
        lines=['<!-- MultiSourceAro live record -->','# 多源 ARO 与声学表征实验','',
            f"更新时间（UTC）：{time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())}。状态：{state}。",'',
            '33 个源模型—表征组合已完成独立开发集校准和 25 步先导检查。',
            f'正式新增优化已完成 {n}/660，迁移解码已完成 {nt}/10560；另复用 220 次既有 PGD 基线。',
            '', '下表每格为“完成数量 / 目标句命中数量”；每格计划 20 条。运行中的小样本比例不代表最终效果。','',
            '| 源模型 | PGD 基线命中/20 | Wav2Vec2 | HuBERT | WavLM |','|---|---:|---:|---:|---:|']
        for mid,row in counts.items():
            base_hits=sum(json.loads((ROOT/s['result']).read_text())['target_score']['exact'] for s in BASELINES[mid]['samples'])
            lines.append('| '+mid+' | '+str(base_hits)+' | '+' | '.join(f"{row[v]['completed']} / {row[v]['target_hits']}" for v in VARIANTS)+' |')
        lines+=['','使用原 Common20 的 20 条语音、原目标文本、500 步及 −35 dB 峰值相对约束。ARO 保留各 ASR 的原生损失，独立比较三种预训练声学表征的第一层输出。',
            '', '权重在独立 dev-clean 五条语音上按固定梯度范数规则校准，正式测试不选参。不同预训练权重的差异作为具体表征系统的比较。',
            '', '正式任务使用 7 张本地 PPU（0、1、2、3、4、5、7）。batch=1，不 pack；模型权重冻结，仅更新波形。额外表征计算单独记入结果；相同步数不等于相同计算量。',
            '', '所有新增源样本完成后，流水线自动执行接收模型解码、说话人配对统计及独立 PCM16 约束审计，再将本文件更新为完整结果。',
            '', '实验记录见 reports/multisource_aro/，日志见 logs/multisource_aro/。']
        if failures:lines+=['','失败任务（不计为模型鲁棒）：',*['- '+p for p in failures]]
        if state!='running':lines+=['','流水线已结束但完整结果尚未生成，不能按计划数量宣称实验完成。检查 formal-pipeline.log 与失败任务记录。']
        save_doc('\n'.join(lines)+'\n')
        if state!='running':return
        time.sleep(30)


if __name__=='__main__':main()
