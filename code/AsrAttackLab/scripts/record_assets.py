"""Hash local experiment assets without traversing credentials or Hub caches."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('ASR_NEMO_CACHE', ROOT/'assets/nemo'))


def record(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    name = ('nemo/' + path.relative_to(CACHE).as_posix() if path.is_relative_to(CACHE)
            else path.relative_to(ROOT.parent).as_posix())
    return {'path': name, 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def main():
    files = [p for p in (ROOT / 'assets/models').rglob('*')
             if p.is_file() and not any(part.startswith('.') for part in p.relative_to(ROOT / 'assets/models').parts)]
    # A05 can also use the NeMo cache for distributed repeat jobs.
    files += list(CACHE.glob('stt_en_conformer_transducer_small/*/*.nemo'))
    model = ROOT.parent / 'uvs/KaldiAsr/.venv/lib/python3.12/site-packages/pocketsphinx/model'
    files += [p for p in model.rglob('*') if p.is_file()]
    with ThreadPoolExecutor(max_workers=2) as pool: records = list(pool.map(record, sorted(set(files))))
    code = []
    for p in (ROOT / 'assets/code').iterdir():
        if (p / '.git').exists():
            code.append({'path': p.relative_to(ROOT).as_posix(), 'commit': subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip()})
    out = ROOT / 'reports/assets_files.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps({'files': records, 'upstream_code': code}, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(out)
    print(json.dumps({'files': len(records), 'bytes': sum(r['bytes'] for r in records), 'report': out.relative_to(ROOT).as_posix()}))


if __name__ == '__main__': main()
