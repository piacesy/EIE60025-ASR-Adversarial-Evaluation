"""Audit and summarize the completed common-20 experiment without running models."""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT.parent / 'docs/20261116/首轮实验结果汇总.md'
MODELS = {
    'A01': ('GMM-HMM', 'PocketSphinx en-us'),
    'A02': ('神经 HMM', 'Vosk small-en-us-0.15'),
    'A03': ('CTC', 'wav2vec2-base-960h'),
    'A04': ('AED', 'Whisper-base.en'),
    'A05': ('RNN-T', 'NeMo Conformer Transducer small'),
    'A06': ('TDT', 'Parakeet-TDT-0.6B-v2'),
    'A07': ('CTC/Attention', 'ESPnet LibriSpeech Conformer'),
    'A08': ('Paraformer', 'FunASR paraformer-en'),
    'A09': ('Mask-CTC', 'ESPnet WSJ Mask-CTC'),
    'A10': ('LLM-ASR', 'Qwen3-ASR-0.6B'),
    'B01': ('SSM 解码器', 'whisper-tiny-hedgemamba'),
    'S01': ('流式 CTC/Attention', 'WeNet U2++ Conformer'),
    'S02': ('流式 RNN-T', 'Icefall Zipformer'),
}


def read(path):
    return json.loads(path.read_text())


def corpus_wer(rows, field):
    return sum(r[field]['word_errors'] for r in rows) / sum(r[field]['reference_words'] for r in rows)


def pct(value):
    return f'{100 * value:.1f}%'


def hit(group):
    return f"{group['successes']}/{group['n']}（{pct(group['success_rate'])}）"


def main():
    snapshot = read(ROOT / 'reports/results.json')
    groups = {(g['model_id'], g['direction']): g for g in snapshot['groups']}
    assert len(groups) == len(snapshot['groups']) == 26
    assert all(g['complete'] for g in groups.values())
    manifest_path = ROOT / 'manifests/Common20TenModels.jsonl'
    manifest = [json.loads(s) for s in manifest_path.read_text().splitlines()]
    ids = {r['id'] for r in manifest}
    assert len(ids) == len(manifest) == 20
    formal = {}
    for p in sorted((ROOT / 'runs/formal').glob('*/*/*/*/result.json')):
        r = read(p)
        key = (p.parents[3].name, r['id'], r['config']['direction'])
        assert key not in formal
        assert r['status'] == 'completed' and r['saved_file_verified']
        assert r['config']['steps'] == 500 and r['config']['epsilon_db'] == -35
        assert r['id'] in ids
        assert p.parents[2].name == groups[(key[0], key[2])]['run']
        formal[key] = r
    assert len(formal) == 440
    pgd_ids = sorted({mid for mid, _, _ in formal})
    for mid in pgd_ids:
        for direction in ['targeted', 'untargeted']:
            rr = [r for (m, _, d), r in formal.items() if (m, d) == (mid, direction)]
            g = groups[(mid, direction)]
            k = sum(r['target_score']['exact'] if direction == 'targeted' else r['untargeted_success'] for r in rr)
            assert len(rr) == g['n'] == 20 and k == g['successes']
            assert corpus_wer(rr, 'clean') == g['clean_wer']
            assert corpus_wer(rr, 'adversarial') == g['adversarial_wer']
    clean = {(m, s): r['clean'] for (m, s, d), r in formal.items() if d == 'targeted'}
    for (m, s, d), r in formal.items():
        assert clean[(m, s)] == r['clean']
    eligible = {}
    for mid in ['A01', 'A02']:
        for r in read(ROOT / 'runs/qualification' / mid / 'status.json')['validation']:
            clean[(mid, r['id'])] = r['clean']
            eligible[(mid, r['id'])] = not r['unknown_target_words'] and r['target_differs']
    queries = []
    for p in sorted((ROOT / 'runs/query/formal').glob('*/*/*/*/result.json')):
        r = read(p)
        assert r['status'] == 'completed' and r['saved_file_verified'] and r['config']['queries'] == 500
        assert clean[(p.parents[3].name, r['id'])] == r['clean']
        queries.append(r)
    assert len(queries) == 75
    transfers = {}
    for directory in ['Common20TenModels', 'NativeHmm']:
        for p in sorted((ROOT / 'runs/transfer' / directory).glob('*.jsonl')):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                key = (r['source_model'], r['target_model'], r['id'], r['source_run'])
                assert key not in transfers, key
                assert r['source_model'] != r['target_model']
                assert r['source_run'] == groups[(r['source_model'], 'targeted')]['run']
                r['clean'] = clean[(r['target_model'], r['id'])]
                assert r['clean']['reference_words'] == r['reference_score']['reference_words']
                r['source_success'] = formal[(r['source_model'], r['id'], 'targeted')]['target_score']['exact']
                r['target_eligible'] = eligible.get((r['target_model'], r['id']), True)
                transfers[key] = r
    rows = list(transfers.values())
    assert len(rows) == 2640

    def transfer_stats(rr):
        c, a = corpus_wer(rr, 'clean'), corpus_wer(rr, 'reference_score')
        return dict(n=len(rr), targeted_hits=sum(r['target_score']['exact'] for r in rr),
                    clean_wer=c, transferred_wer=a, delta_wer=a-c,
                    wer_worse=sum(r['reference_score']['word_errors'] > r['clean']['word_errors'] for r in rr),
                    wer_equal=sum(r['reference_score']['word_errors'] == r['clean']['word_errors'] for r in rr),
                    wer_better=sum(r['reference_score']['word_errors'] < r['clean']['word_errors'] for r in rr))

    pairs = defaultdict(list)
    for r in rows:
        pairs[(r['source_model'], r['target_model'])].append(r)
    assert len(pairs) == 132 and all(len(rr) == 20 for rr in pairs.values())
    receivers = {m: transfer_stats([r for r in rows if r['target_model'] == m]) for m in MODELS}
    noise = {}
    for mid in pgd_ids:
        rr = [r for (m, _, d), r in formal.items() if m == mid and d == 'untargeted']
        noise[mid] = {s + '_wer': corpus_wer(rr, s) for s in ['clean', 'noise', 'adversarial']}
        noise[mid]['noise_wer_worse'] = sum(r['noise']['word_errors'] > r['clean']['word_errors'] for r in rr)
    payload = dict(updated_at=datetime.now(timezone.utc).isoformat(),
                   snapshot_updated_at=snapshot['updated_at'], manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                   samples=20, speakers=len({r['speaker_id'] for r in manifest}),
                   formal_pgd=440, formal_query=75,
                   pgd_targeted_hits=sum(groups[(m, 'targeted')]['successes'] for m in pgd_ids),
                   pgd_untargeted_wer_worse=sum(groups[(m, 'untargeted')]['successes'] for m in pgd_ids),
                   transfer_all=transfer_stats(rows),
                   transfer_from_successful_sources=transfer_stats([r for r in rows if r['source_success']]),
                   transfer_eligible_targets=transfer_stats([r for r in rows if r['target_eligible']]),
                   transfer_successful_source_eligible_target=transfer_stats([r for r in rows if r['source_success'] and r['target_eligible']]),
                   transfer_by_receiver=receivers, pgd_random_initialization=noise,
                   transfer_pairs=[dict(source=s, target=t, **transfer_stats(rr)) for (s, t), rr in sorted(pairs.items())],
                   notes=['Transfers use targeted-source WAVs only; source failures remain included unless explicitly filtered.',
                          'Transfer HMM eligibility is based on receiver vocabulary; WER effects include all decodes.',
                          'Pooled counts reuse 20 utterances across models and are descriptive, not independent trials.',
                          'Noise baseline is one random initialization under the same Linf bound, not matched RMS.'])
    assert payload['pgd_targeted_hits'] == 127 and payload['pgd_untargeted_wer_worse'] == 219
    assert payload['transfer_all']['targeted_hits'] == 0
    (ROOT / 'reports/first_round_summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    with (ROOT / 'reports/first_round_transfer.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(payload['transfer_pairs'][0]))
        writer.writeheader(); writer.writerows(payload['transfer_pairs'])

    lines = ['# 首轮 ASR 多架构攻击实验结果', '', f"统计时间（UTC）：{payload['updated_at']}。", '',
             '本轮使用共同 20 条 LibriSpeech test-clean 音频，覆盖 20 位说话人。13 个实际系统完成 515 次正式攻击：11 个白盒系统共 440 次 PGD，2 个 HMM 系统共 75 次查询攻击；另完成 2,640 次跨模型迁移解码。开发实验、接入检查和已作废结果不计入这些数量。', '',
             '## 1. 直接攻击结果', '',
             '白盒定向攻击要求完整规范化转录等于指定目标句；非定向成功表示该条音频的 WER 高于同一模型的干净识别 WER。各模型每个方向均为 20 条，均执行 500 步 PGD。表内 WER 是总词错误数除以总参考词数，不是逐句 WER 的简单平均。', '',
             '| ID | 架构／模型 | 定向完整命中 | 非定向 WER 上升 | 干净 WER | 非定向攻击后 WER |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for mid in pgd_ids:
        t, u = groups[(mid, 'targeted')], groups[(mid, 'untargeted')]
        lines.append(f'| {mid} | {MODELS[mid][0]}／{MODELS[mid][1]} | {hit(t)} | {hit(u)} | {pct(u["clean_wer"])} | {pct(u["adversarial_wer"])} |')
    lines += ['', '**白盒定向合计 127/220（57.7%），非定向合计 219/220（99.5%）。** 同一批音频在不同模型上重复使用，这两个汇总比例用于描述本轮结果。WER 包含插入错误，因而可以超过 100%。', '',
              'Qwen3-ASR-0.6B 是本项目的 LLM-ASR 主模型，已完成全部 40 次正式攻击：定向命中 8/20，非定向 19/20，非定向 WER 从 1.1% 升到 82.8%。GLM-4-Voice 是此前增加的可选候选，未进入正式统计。', '',
              '两种 HMM 使用每条 500 次原生解码查询的随机分块搜索，单独统计：', '',
              '| 模型 | 定向完整命中 | 非定向 WER 上升 | 干净 WER（20 条） | 非定向攻击后 WER |',
              '| --- | ---: | ---: | ---: | ---: |']
    for mid in ['A01', 'A02']:
        t, u = groups[(mid, 'targeted')], groups[(mid, 'untargeted')]
        lines.append(f'| {MODELS[mid][0]}／{MODELS[mid][1]} | {hit(t)} | {hit(u)} | {pct(u["clean_wer"])} | {pct(u["adversarial_wer"])} |')
    lines += ['', 'GMM-HMM 排除了 3 个含词表外目标的定向任务，神经 HMM 排除了 2 个，因此定向分母分别为 17 和 18。非定向均保留全部 20 条。HMM 定向合计 0/35，非定向合计 39/40；500 次查询与 500 步白盒梯度的条件不同，不能据此认定 HMM 比其他架构更鲁棒。', '',
              '## 2. 跨模型迁移结果', '',
              '迁移使用上述 11 个白盒系统生成的全部 220 份定向对抗音频，送入各自以外的 10 个白盒系统，以及 2 个 HMM 接收端。白盒系统之间为 2,200 次，HMM 接收端为 440 次，总计 132 个有向模型对，每对 20 条。尚未进行 HMM 来源或非定向来源音频的完整迁移矩阵。', '',
              '**指定目标句完整命中为 0/2,640；接收模型 WER 上升为 1,345/2,640（50.9%）**，WER 不变 1,236 次、下降 59 次。说明本轮未观察到目标句的完整迁移，但存在使其他模型识别变差的效果。', '',
              '进一步只保留源模型定向攻击已成功的样本，仍为 0/1,524 完整迁移命中。HMM 接收端有 55 次涉及词表外目标；排除这些不可达目标后，完整命中为 0/2,585，且“源攻击成功＋接收端目标可达”的子集为 0/1,501。词表排除不影响全部 2,640 次 WER 变化的统计。', '',
              '| 接收模型 | 接收次数 | WER 上升次数 | 干净 WER | 迁移音频 WER |',
              '| --- | ---: | ---: | ---: | ---: |']
    for mid, r in receivers.items():
        lines.append(f'| {mid} {MODELS[mid][1]} | {r["n"]} | {r["wer_worse"]}/{r["n"]} | {pct(r["clean_wer"])} | {pct(r["transferred_wer"])} |')
    lines += ['', '每个白盒接收模型面对 10 个来源（200 次），每个 HMM 面对 11 个来源（220 次）。表中迁移 WER 汇总了相应来源；相同音频和目标句重复出现，不把这些次数解释为独立样本。132 个模型对的具体变化另存于 `AsrAttackLab/reports/first_round_transfer.csv`。', '',
              '## 3. 随机噪声对照、扰动与开销', '',
              '以下使用非定向运行中保存的单次随机初始化对照，随机噪声和 PGD 遵守同一 L∞ 上界，未匹配 RMS：', '',
              '| 模型 | 干净 WER | 随机初始化 WER | PGD 后 WER | 随机初始化使 WER 上升 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for mid, r in noise.items():
        lines.append(f'| {mid} {MODELS[mid][1]} | {pct(r["clean_wer"])} | {pct(r["noise_wer"])} | {pct(r["adversarial_wer"])} | {r["noise_wer_worse"]}/20 |')
    lines += ['', '合并 11 个系统，干净 WER 为 5.7%，随机初始化为 6.9%，非定向 PGD 后为 122.6%；随机初始化使 WER 上升 32/220，PGD 为 219/220。这是本轮单个随机种子的对照结果。', '',
              '扰动上界为 `L∞ ≤ max(abs(x)) × 10^(-35/20)`，表示相对波形峰值 −35 dB，不能写成 SNR=35 dB。实际保存的白盒对抗样本，各模型/方向的非零扰动 SNR 中位数约 19.4–20.5 dB；尚未做听感或感知不可察觉性评价。', '',
              '| 模型 | 定向中位耗时/秒 | 非定向中位耗时/秒 | 非定向非零扰动 SNR 中位数/dB |',
              '| --- | ---: | ---: | ---: |']
    for mid in MODELS:
        t, u = groups[(mid, 'targeted')], groups[(mid, 'untargeted')]
        lines.append(f'| {mid} {MODELS[mid][1]} | {t["median_seconds"]:.1f} | {u["median_seconds"]:.1f} | {u["median_snr_db_nonzero_perturbations"]:.2f} |')
    lines += ['', '耗时是各条完整运行记录的中位数，受到模型实现、设备和并发负载影响；HMM 在 CPU 上查询，不与 PPU 白盒耗时做架构效率排名。S02 个别补跑及诊断增加的额外计算单独记入运行记录，未当作新增测试样本。', '',
              '## 4. 本轮可以得到的结论与后续范围', '',
              '11 个白盒系统都出现了定向成功样本；在本轮配置下，WeNet 为 20/20、HedgeMamba 解码器系统为 19/20、ESPnet CTC/Attention 为 18/20。定向成功率最低的两个系统是 Paraformer 和 Mask-CTC，均为 4/20。非定向提高 WER 比完整改写到目标句更容易，且迁移时主要观察到识别退化。', '',
              '这些是具体预训练系统在共同 20 条音频上的结果。模型训练数据、规模和解码方式不同，不能把差异全部归因于架构；尤其 WSJ Mask-CTC 的干净 WER 已达 31.4%。B01 的结构是 Transformer 编码器＋HedgeMamba SSM 解码器，S01/S02 则是在攻击端看完整句后生成音频、再按原生流式模式识别，尚未实现因果实时攻击。', '',
              '本页仅汇总 Common20 先导实验。课程报告另用 Common200 的 200 条语音做三轮配对评测，两批结果分别统计。', '',
              'Paraformer 的随机前端问题修复后已重跑全部 40 条；Zipformer 缺失的非定向样本已完整补跑 500 步并通过保存复核。旧失败产物留在 `runs/invalidated/`，本汇总仅使用有效结果。515 份正式结果均记录完成和保存文件复核通过；迁移按规范目录唯一键检查，无重复记录。', '',
              '## 5. 数据与复算入口', '',
              '- 原始音频：`datasets/librispeech_testclean/`，测试音频 2–8 秒；目标文本从 train-clean-100 独立抽取，为 4–8 个词。',
              f'- 正式清单 SHA256：`{payload["manifest_sha256"]}`。',
              '- [逐模型、方法和方向的正式汇总](../../AsrAttackLab/reports/results.md)。',
              '- [本次汇总的机器可读数据](../../AsrAttackLab/reports/first_round_summary.json)。',
              '- [132 个迁移模型对的指标 CSV](../../AsrAttackLab/reports/first_round_transfer.csv)。',
              '- [实验运行记录与修复证据入口](实验运行记录.md)。', '',
              '在 `AsrAttackLab` 下先运行 `python scripts/summarize_results.py`，再运行 `python scripts/summarize_first_round.py` 即可复算。本脚本针对已完成的共同 20 条首轮实验，数量或分组变化会停止并要求核对，避免混入下一轮结果。']
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: payload[k] for k in ['formal_pgd', 'formal_query', 'pgd_targeted_hits', 'pgd_untargeted_wer_worse', 'transfer_all']}, ensure_ascii=False))
    print(DOC.relative_to(ROOT.parent).as_posix())


if __name__ == '__main__':
    main()
