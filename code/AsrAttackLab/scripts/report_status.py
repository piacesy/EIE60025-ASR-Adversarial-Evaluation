"""Summarize actual artifacts; no missing run is counted as attack failure."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    registry=json.loads((ROOT/'configs/models.json').read_text())
    records=[]
    qualifications={}
    for spec in registry:
        mid=spec['id']
        qpath=ROOT/'runs/qualification'/mid/'status.json'
        q=json.loads(qpath.read_text()) if qpath.exists() else {}
        qualifications[mid]=q
        formal=[]
        for p in (ROOT/'runs/formal'/mid).glob('*/*/*/result.json'):
            r=json.loads(p.read_text())
            formal.append(r)
        targeted=[r for r in formal if r['config']['direction']=='targeted']
        untargeted=[r for r in formal if r['config']['direction']=='untargeted']
        record={'id':mid,'architecture':spec['architecture'],'model':spec['model'],
                'status':q.get('status','not_integrated'),'qualification_samples':len(q.get('checks',[])),
                'blocker':q.get('error',spec.get('blocker')),'formal_completed':len(formal),
                'targeted_completed':len(targeted),'targeted_exact_hits':sum(r['target_score']['exact'] for r in targeted),
                'untargeted_completed':len(untargeted),'untargeted_wer_increases':sum(r['untargeted_success'] for r in untargeted),
                'transfer_decodes':0}
        query_results=[json.loads(p.read_text()) for p in (ROOT/'runs/query/formal'/mid).glob('*/*/*/result.json')]
        record['query_formal_completed']=len(query_results)
        record['query_targeted_completed']=sum(r['config']['direction']=='targeted' for r in query_results)
        record['query_targeted_hits']=sum(r['config']['direction']=='targeted' and r['target_score']['exact'] for r in query_results)
        record['query_excluded']=len(list((ROOT/'runs/query/formal'/mid).glob('*/*/*/excluded.json')))
        record['runtime_errors']=len(list((ROOT/'runs/formal'/mid).glob('*/*/*/error.json')))
        transfer_keys=set()
        for p in (ROOT/'runs/transfer').glob(f'*/{mid}.jsonl'):
            for line in p.read_text().splitlines():
                r=json.loads(line)
                transfer_keys.add((r['source_model'],r['id'],r.get('source_run')))
        record['transfer_decodes']=len(transfer_keys)
        if targeted:
            record['clean_corpus_wer']=sum(r['clean']['word_errors'] for r in targeted)/sum(r['clean']['reference_words'] for r in targeted)
        records.append(record)
    campaigns=[]
    for p in (ROOT/'runs/campaigns').glob('*/state.json'):
        d=json.loads(p.read_text());d['name']=p.parent.name
        proc=Path('/proc')/str(d['pid'])/'cmdline'
        d['process_alive']=proc.exists() and any(x in proc.read_bytes() for x in (b'run_campaign.py', b'queue_', b'finalize_campaign.py', b'repair_zipformer_case.py'))
        campaigns.append(d)
    result={'updated_at':datetime.now(timezone.utc).isoformat(),'models':records,'campaigns':campaigns}
    report=ROOT/'reports/status.json'
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'reports/qualification.json').write_text(json.dumps(qualifications,ensure_ascii=False,indent=2)+'\n')
    lines=['# 实验实时状态', '', f"更新时间（UTC）：{result['updated_at']}",'',
           '| ID | 架构 | 接入状态 | 检查音频 | 正式 PGD 完成 | 定向命中/已完成 | 非定向 WER 上升/已完成 | 正式查询攻击完成 |',
           '| --- | --- | --- | ---: | ---: | --- | --- | ---: |']
    for r in records:
        lines.append(f"| {r['id']} | {r['architecture']} | {r['status']} | {r['qualification_samples']} | {r['formal_completed']} | {r['targeted_exact_hits']}/{r['targeted_completed']} | {r['untargeted_wer_increases']}/{r['untargeted_completed']} | {r['query_formal_completed']} |")
    lines+=['','计数来自已保存并重读验证的 `result.json`。查询攻击与 PGD 分列，开发集和 `runs/invalidated/` 不混入正式计数。这是脚本运行时的快照，可重新运行 `python scripts/report_status.py` 刷新。','', '## 尚未完成白盒接入的分支','']
    lines += [f"- {r['id']}：{r['blocker'] or r['status']}" for r in records if r['status']!='attack_ready']
    lines+=['','## 任务状态（含已结束与历史记录）','']
    for c in campaigns:
        detail='、'.join(f"{m}:{s['stage']}" for m,s in c.get('models',{}).items()) or c.get('stage','unknown')
        lines.append(f"- `{c['name']}`：PID `{c['pid']}`，进程存活 `{c['process_alive']}`；"+detail)
    (ROOT/'reports/status.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'report':str(report),'formal_completed':sum(r['formal_completed'] for r in records),'active_campaigns':[c['name'] for c in campaigns if c['process_alive']]},ensure_ascii=False))


if __name__=='__main__':main()
