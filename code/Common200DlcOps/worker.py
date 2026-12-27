"""Invoke an unchanged Common200 worker in a fresh process per assignment."""
import argparse
import os
import tempfile
from plan import GROUPS, SEEDS, bind, c, require

p = argparse.ArgumentParser()
p.add_argument('name', choices=SEEDS)
p.add_argument('stage', choices=['generate','transfer','probe'])
p.add_argument('model', choices=c.RECEIVERS)
p.add_argument('device')
p.add_argument('indices')
p.add_argument('variant', nargs='?')
p.add_argument('--only-source')
args = p.parse_args()
folder = bind(args.name)
import common200_worker as w
import multisource_aro as native
import torch

if args.device != 'cpu':
    torch.cuda.set_device(torch.device(args.device))
if args.model not in ('A07','A09'):
    # Native ESPnet loaders modify a shared YAML and retain the original global lock.
    native.STUDY = native.Path(tempfile.gettempdir()) / 'common200_load' / args.device
protocol = w.check_protocol()
indices = [int(i) for i in args.indices.split(',')]
require(len(indices) == len(set(indices)) and all(0 <= i < 200 for i in indices), 'indices')
data = c.rows()
selected = [data[i] for i in indices]
args.shard, args.shards = 0, 1
w.rows = lambda *a, **kw: c.rows(*a, **kw) if a or kw else selected
groups = [g for g in GROUPS if args.only_source is None or (g['source'],g['variant']) == (args.only_source,args.variant)]
require(groups, 'empty assignment')
w.experiments = lambda: groups
if args.stage == 'probe':
    w.seed_everything(c.BASE['seed'])
    model = w.source(args.model, args.device)
    r = selected[0]
    text = model.decode(w.checked_audio(r,args.device))
    baseline = c.read_json(folder / 'validation' / args.model / (r['id']+'.json'))['clean_text']
    require(w.normalize(text) == w.normalize(baseline), 'clean mismatch ' + args.model)
    print('PROBE_OK', args.model, args.device, torch.__version__, flush=True)
elif args.stage == 'generate':
    require(c.group(args.model, args.variant) in GROUPS, 'not part of repeat')
    w.generate(args, protocol)
else:
    w.transfer(args, protocol)
