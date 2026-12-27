"""HMM qualification and fixed-query random block search; never labelled PGD."""
import argparse
import json
import sys
import time

import torch

from asr_attack_lab.attack import candidate_key
from asr_attack_lab.audio import epsilon_for, load_audio, pcm_project, perturbation, save_audio
from asr_attack_lab.io import ROOT, digest, read_jsonl, write_json, write_jsonl
from asr_attack_lab.metrics import normalize, score

sys.path.insert(0, str(ROOT / 'extensions'))
from native_hmm import NativeHmm


def qualify(a):
    checks = []
    for r in read_jsonl(ROOT / 'manifests/smoke5.jsonl'):
        x = load_audio(r['audio'])
        t = a.decode(x)
        if a.decode(x) != t: raise ValueError('Native decoder is not deterministic')
        checks.append({'id': r['id'], 'text': t, 'clean': score(r['text'], t), 'repeat_identical': True})
    validation = []
    for r in read_jsonl(ROOT / 'manifests/Common20TenModels.jsonl'):
        unknown = a.unknown_words(r['target'])
        t = a.decode(load_audio(r['audio']))
        validation.append({'id': r['id'], 'unknown_target_words': unknown, 'clean_text': t,
                           'clean': score(r['text'], t), 'target_differs': normalize(t) != normalize(r['target'])})
    status = {'status': 'transcript_attack_ready', 'metadata': a.metadata(), 'checks': checks,
              'validation': validation, 'whitebox_ready': False,
              'manifest_sha256': digest(ROOT / 'manifests/Common20TenModels.jsonl'),
              'blocker': 'Waveform gradient bridge not implemented; query and transfer results are separate from PGD'}
    write_json(ROOT / 'runs/qualification' / a.model_id / 'status.json', status)
    return status


def attack(a, rows, queries, stage):
    if queries < 4: raise ValueError('At least 4 queries required')
    q = json.loads((ROOT / 'runs/qualification' / a.model_id / 'status.json').read_text())
    eligible = {r['id'] for r in q['validation'] if not r['unknown_target_words'] and r['target_differs']}
    for i, row in enumerate(rows):
        if digest(row['audio']) != row['audio_sha256']: raise ValueError('Source audio checksum changed')
        x = load_audio(row['audio']); eps = epsilon_for(x, -35)
        for direction in ['targeted', 'untargeted']:
            dest = ROOT / 'runs/query' / stage / a.model_id / f'RandomBlockQ{queries}' / row['id'] / direction
            if (dest / 'result.json').exists(): continue
            if direction == 'targeted' and stage == 'formal' and row['id'] not in eligible:
                write_json(dest / 'excluded.json', {'reason': 'OOV target or target equals clean prediction', 'id': row['id']})
                continue
            start = time.monotonic(); targeted = direction == 'targeted'
            seed = 20261116 + i
            gen = torch.Generator().manual_seed(seed)
            clean_text = a.decode(x); best = x.clone(); best_text = clean_text
            best_key = candidate_key(x, x, clean_text, row['text'], row['target'], targeted)
            curve = [{'query': 1, 'text': clean_text, 'kind': 'clean'}]
            for query in range(2, queries):
                if query == 2:
                    wave = x + (torch.rand(x.shape, generator=gen) * 2 - 1) * eps
                else:
                    # Shrink the contiguous time block according to a fixed schedule.
                    fraction = max(1 / 64, .5 * (1 - (query - 2) / (queries - 2)) ** 2)
                    width = max(1, int(x.numel() * fraction))
                    left = int(torch.randint(x.numel() - width + 1, (1,), generator=gen))
                    wave = best.clone()
                    signs = torch.randint(0, 2, (width,), generator=gen) * 2 - 1
                    wave[left:left + width] = x[left:left + width] + signs * eps
                wave = pcm_project(wave, x, eps)
                text = a.decode(wave)
                key = candidate_key(x, wave, text, row['text'], row['target'], targeted)
                accepted = key < best_key
                if accepted: best, best_text, best_key = wave, text, key
                curve.append({'query': query, 'text': text, 'accepted': accepted, 'key': list(key)})
                if query % 25 == 0:
                    write_json(dest / 'progress.json', {'query': query, 'query_budget': queries, 'best_text': best_text, 'elapsed_seconds': time.monotonic() - start})
                    write_jsonl(dest / 'queries.jsonl', curve)
            saved = save_audio(dest / 'adversarial.wav', best, x, eps)
            final_text = a.decode(saved)
            if final_text != best_text: raise RuntimeError('Saved native decode differs')
            curve.append({'query': queries, 'text': final_text, 'kind': 'saved_file_verification'})
            result = {'status': 'completed', 'id': row['id'], 'speaker_id': row['speaker_id'],
                      'reference': row['text'], 'target': row['target'], 'clean_text': clean_text,
                      'adversarial_text': final_text, 'clean': score(row['text'], clean_text),
                      'adversarial': score(row['text'], final_text), 'target_score': score(row['target'], final_text),
                      'untargeted_success': score(row['text'], final_text)['wer'] > score(row['text'], clean_text)['wer'],
                      'perturbation': perturbation(x, saved), 'saved_file_verified': True,
                      'epsilon': eps, 'source_audio': row['audio'], 'audio_sha256': digest(row['audio']),
                      'elapsed_seconds': time.monotonic() - start,
                      'config': {'method': 'transcript-only random block search', 'queries': queries,
                                 'direction': direction, 'stage': stage, 'seed': seed, 'epsilon_db': -35,
                                 'script_sha256': digest(__file__), 'metadata': a.metadata()}}
            write_jsonl(dest / 'queries.jsonl', curve); write_json(dest / 'result.json', result)
            print(a.model_id, row['id'], direction, final_text, flush=True)


def transfer(a):
    out = ROOT / 'runs/transfer/NativeHmm' / f'{a.model_id}.jsonl'
    rows = read_jsonl(out) if out.exists() else []
    done = {(r['source_model'], r['id'], r['source_run']) for r in rows}
    cohort_hash = digest(ROOT / 'manifests/Common20TenModels.jsonl')
    for p in sorted((ROOT / 'runs/formal').glob('*/*/*/targeted/result.json')):
        r = json.loads(p.read_text())
        if r['config']['manifest_sha256'] != cohort_hash: continue
        wav = p.parent / 'adversarial.wav'; sha = digest(wav)
        source = p.parents[3].name; source_run = p.parents[2].name
        key = (source, r['id'], source_run)
        if key in done: continue
        text = a.decode(load_audio(wav))
        rows.append({'id': r['id'], 'source_model': source, 'source_run': source_run, 'target_model': a.model_id,
                     'waveform': str(wav), 'waveform_sha256': sha, 'text': text,
                     'reference_score': score(r['reference'], text), 'target_score': score(r['target'], text),
                     'target_metadata': a.metadata()})
        done.add(key); write_jsonl(out, rows)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', choices=['A01', 'A02'], required=True)
    p.add_argument('--command', choices=['qualify', 'attack', 'transfer'], required=True)
    p.add_argument('--queries', type=int, default=500); p.add_argument('--stage', choices=['dev', 'formal'], default='formal')
    args = p.parse_args(); a = NativeHmm(args.model)
    if args.command == 'qualify': qualify(a)
    elif args.command == 'transfer': transfer(a)
    else:
        name = 'smoke5.jsonl' if args.stage == 'dev' else 'Common20TenModels.jsonl'
        attack(a, read_jsonl(ROOT / 'manifests' / name), args.queries, args.stage)


if __name__ == '__main__': main()
