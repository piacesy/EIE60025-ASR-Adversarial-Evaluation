"""Launch an extra adapter while preserving the active campaign's core files."""
import hashlib
import sys

from asr_attack_lab import cli, runner
from asr_attack_lab.io import ROOT

sys.path.insert(0, str(ROOT / 'extensions'))
from hedgemamba_adapter import HedgeMambaAdapter

native_load = runner.load_adapter
native_runtime = runner.runtime


def load(spec, device):
    if spec['id'] == 'B01':
        return HedgeMambaAdapter(spec, device)
    return native_load(spec, device)


def runtime():
    result = native_runtime()
    h = hashlib.sha256(result['source_sha256'].encode())
    for p in [ROOT / 'extensions/hedgemamba_adapter.py', ROOT / 'scripts/run_extension.py']:
        h.update(p.name.encode()); h.update(p.read_bytes())
    result['source_sha256'] = h.hexdigest()
    return result


runner.load_adapter = load
runner.runtime = runtime
cli.main()
