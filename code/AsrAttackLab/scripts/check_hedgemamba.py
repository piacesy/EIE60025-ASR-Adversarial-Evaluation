"""Check an additional backbone without changing an active experiment's code."""
import argparse
import json
import sys

from asr_attack_lab.io import ROOT, read_jsonl, write_json
from asr_attack_lab.audio import load_audio
from asr_attack_lab.metrics import score
from asr_attack_lab.runner import gradient_check

sys.path.insert(0, str(ROOT / 'extensions'))
from hedgemamba_adapter import HedgeMambaAdapter


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    spec = json.loads((ROOT / 'assets/models/B01/asset_revision.json').read_text())
    spec.update(id='B01', architecture='SSM-ASR', environment='MambaAsr')
    a = HedgeMambaAdapter(spec, args.device)
    results = []
    for i, row in enumerate(read_jsonl(ROOT / 'manifests/smoke5.jsonl')):
        x = load_audio(row['audio'], args.device)
        frontend = a.frontend_check(x)
        text = a.decode(x)
        g = gradient_check(a, x, row['target'], difference=i == 0)
        results.append({'id': row['id'], 'text': text, 'score': score(row['text'], text), 'frontend': frontend, 'gradient': g})
        write_json(ROOT / 'runs/qualification/B01/candidate_check.json', {'metadata': a.metadata(), 'results': results})
        print(results[-1], flush=True)


if __name__ == '__main__':
    main()
