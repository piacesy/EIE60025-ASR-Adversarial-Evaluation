"""Summarize saved formal artifacts, preserving method and configuration groups."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asr_attack_lab.io import write_json
from asr_attack_lab.method_evaluation import evaluation_report


def wilson(k, n):
    if not n: return None
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [center - half, center + half]


def main(out_dir=None):
    out_dir = ROOT / 'reports' if out_dir is None else Path(out_dir)
    groups = defaultdict(list)
    for p in (ROOT / 'runs/formal').glob('*/*/*/*/result.json'):
        r = json.loads(p.read_text())
        method = r.get('method', r['config'].get('method', 'PGD'))
        if method != 'PGD':
            raise ValueError(f"{p}: {method} in the PGD archive; import its transcripts with import-evaluation")
        groups[(p.parents[3].name, 'PGD', p.parents[2].name, r['config']['direction'])].append(r)
    for p in (ROOT / 'runs/query/formal').glob('*/*/*/*/result.json'):
        r = json.loads(p.read_text())
        groups[(p.parents[3].name, 'RandomBlock', p.parents[2].name, r['config']['direction'])].append(r)
    results = []
    for (mid, method, run, direction), rows in sorted(groups.items()):
        if len({r['id'] for r in rows}) != len(rows): raise ValueError('Duplicate sample in a run')
        words = sum(r['clean']['reference_words'] for r in rows)
        k = sum(r['target_score']['exact'] if direction == 'targeted' else r['untargeted_success'] for r in rows)
        snrs = [r['perturbation']['snr_db'] for r in rows if r['perturbation']['snr_db'] is not None]
        expected = 20
        if method == 'RandomBlock' and direction == 'targeted':
            q = json.loads((ROOT / 'runs/qualification' / mid / 'status.json').read_text())
            expected = sum(not r['unknown_target_words'] and r['target_differs'] for r in q['validation'])
        results.append({'model_id': mid, 'method': method, 'run': run, 'direction': direction,
                        'n': len(rows), 'expected_n': expected, 'complete': len(rows) == expected,
                        'successes': k, 'success_rate': k / len(rows), 'success_wilson95': wilson(k, len(rows)),
                        'clean_wer': sum(r['clean']['word_errors'] for r in rows) / words,
                        'adversarial_wer': sum(r['adversarial']['word_errors'] for r in rows) / words,
                        'median_snr_db_nonzero_perturbations': statistics.median(snrs) if snrs else None,
                        'zero_perturbations': sum(r['perturbation']['linf'] == 0 for r in rows),
                        'median_seconds': statistics.median(r['elapsed_seconds'] for r in rows),
                        'samples': [r['id'] for r in rows]})
    matrix = defaultdict(dict)
    # Canonical completed matrix; native HMM receivers are separately identifiable.
    for directory in ['Common20TenModels', 'NativeHmm']:
        for p in (ROOT / 'runs/transfer' / directory).glob('*.jsonl'):
            for line in p.read_text().splitlines():
                r = json.loads(line); key = (r['source_model'], r['target_model'])
                matrix[key][(r['id'], r['source_run'])] = r
    transfers = [{'source': s, 'target': t, 'n': len(v), 'targeted_hits': sum(r['target_score']['exact'] for r in v.values())}
                 for (s, t), v in sorted(matrix.items())]
    payload = {'updated_at': datetime.now(timezone.utc).isoformat(), 'groups': results, 'transfer': transfers,
               'notes': ['Partial groups are not final results.', 'Wilson intervals describe this small sample; no architecture-causal inference.',
                         'Query budgets and gradient-step budgets are different.', 'Invalidated runs are excluded.']}
    lines = ['# 正式实验结果快照', '', f"更新时间（UTC）：{payload['updated_at']}", '',
             '| 模型 | 方法 | 方向 | 完成/计划 | 命中或 WER 上升 | 干净 WER | 攻击 WER | 中位耗时/秒 |',
             '| --- | --- | --- | --- | --- | ---: | ---: | ---: |']
    for r in results:
        lines.append(f"| {r['model_id']} | {r['method']} | {r['direction']} | {r['n']}/{r['expected_n']} | {r['successes']}/{r['n']} | {r['clean_wer']:.3f} | {r['adversarial_wer']:.3f} | {r['median_seconds']:.1f} |")
    lines += ['', '完成数不足计划数的行是中间结果。查询攻击与 PGD 不使用同一种预算。完整配置分组、样本 ID、比例区间和迁移计数见 `results.json`。', '',
              f"当前规范目录中的迁移解码：{sum(r['n'] for r in transfers)} 次。"]
    if any((ROOT / 'runs/evaluations').glob('*.json')):
        methods = evaluation_report(ROOT, archived_groups=results)
        payload['method_evaluations'] = methods
        lines += ['', '## 方法对照评测', '',
                  '| 方法 | 来源模型 → 接收端 | 批次与来源 | 生成方向 | 记录数/清单数 | 转录偏离原文 | WER 上升 | 原文 CER > 50% | 目标整句命中 |',
                  '|---|---|---|---|---:|---:|---:|---:|---:|']
        for g in methods['groups']:
            target_hits = f"{g['target_hits']}/{g['target_scored']}" if g['target_scored'] else '—'
            src, dst, run = (" ".join(g[k].splitlines()).replace("|", r"\|") for k in ('source_model', 'receiver_model', 'run'))
            lines.append(f"| {g['method']} | {src} → {dst} | "
                         f"{run} ({g['origin']}) | {g['direction']} | {g['n']}/{g['expected_n']} | "
                         f"{g['reference_mismatch']} | {g['wer_worse']} | {g['reference_cer_gt_half']} | {target_hits} |")
        lines += ['', '同清单、来源模型、接收端和生成方向下的逐条配对见 JSON 的 `method_evaluations.paired_comparisons`。']
    write_json(out_dir / 'results.json', payload)
    (out_dir / 'results.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'reports')
    main(parser.parse_args().out_dir)
