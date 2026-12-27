"""Build isolated repeats of the existing Common200 evaluation; no model code."""
from collections import defaultdict
import csv
import math
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / 'AsrAttackLab'
sys.path[:0] = [str(LAB / 'scripts'), str(LAB / 'src')]
import common200_lib as c

STATE = HERE / 'state'
SEEDS = {'seed2': 20262116, 'seed3': 20263116}
VARIANTS = ['PGD-targeted', *('ARO-' + name for name in c.REPS)]
GROUPS = [g for g in c.experiments() if g['variant'] in VARIANTS]
ENVS = c.specifications()
NODES, GPUS, SLOTS = 8, 8, 3
WIDTH = GPUS * SLOTS
PARENT = c.REPORT / 'protocol.json'
NEMO = Path('stt_en_conformer_transducer_small/a755afe69952642a8410330876938b83/stt_en_conformer_transducer_small.nemo')


def python_for(mid):
    return HERE.parent / 'uvs' / ENVS[mid]['environment'] / '.venv/bin/python'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_inputs():
    original = c.read_json(PARENT)
    require(original['base'] == c.BASE and original['manifest_sha256'] == c.digest(c.MANIFEST), 'base changed')
    for name, sha in original['pinned_files'].items():
        require(c.digest(LAB.parent/name) == sha, name)
    data = c.rows()
    refs = c.read_json(c.TARGETS)
    seal = c.read_json(str(c.MANIFEST) + '.seal.json')
    require(seal['target_reference_sha256'] == c.digest(c.TARGETS), 'targets')
    require([r['cohort_index'] for r in data] == list(range(200)), 'index')
    require(len({r['id'] for r in data}) == 200 and len(refs) == 200, 'cohort')
    for r in data + list(refs.values()):
        require(c.digest(LAB/r['audio']) == r['audio_sha256'], r['audio'])
    for mid in c.RECEIVERS:
        evidence = seal['validation'][mid]
        require([v['id'] for v in evidence] == [r['id'] for r in data], mid)
        require(python_for(mid).is_file(), mid)
        for v in evidence:
            path = c.RUN / 'validation' / mid / (v['id'] + '.json')
            require(c.digest(path) == v['sha256'], str(path))
    return original


def partition(items, n):
    bins = [[] for _ in range(n)]
    costs = [0.] * n
    for sec, idx in sorted(items, reverse=True):
        i = min(range(n), key=costs.__getitem__)
        bins[i].append(idx)
        costs[i] += sec
    return list(zip(costs, bins))


def schedule():
    idx = {r['id']: r['cohort_index'] for r in c.rows()}
    times = defaultdict(list)
    with (c.REPORT / 'source_observations.csv').open() as f:
        for r in csv.DictReader(f):
            if r['variant'] in VARIANTS:
                times[r['source'], r['variant']].append((float(r['seconds']), idx[r['id']]))
    require(len(times) == 44, 'incomplete timing data')
    lanes = [dict(seconds=0., tasks=[]) for _ in range(WIDTH*NODES)]
    def assign(i, task):
        lanes[i]['tasks'].append(task)
        lanes[i]['seconds'] += task['seconds']
    other = []
    for (mid, variant), items in sorted(times.items()):
        v = VARIANTS.index(variant)
        if mid == 'S02':
            n, start = 30, 30*v
        elif mid == 'S01':
            n, start = 6, 120+6*v
        else:
            n, start = math.ceil(sum(t for t, _ in items)/1800), None
        for offset, (cost, indices) in enumerate(partition(items, n)):
            task = dict(model=mid, variant=variant, indices=indices, seconds=round(cost, 2))
            if start is None:
                other.append(task)
            else:
                assign(start+offset, task)
    for t in sorted(other, key=lambda x: -x['seconds']):
        i = min(range(144,192), key=lambda k: lanes[k]['seconds'])
        assign(i, t)
    for lane in lanes:
        merged = {}
        for task in lane['tasks']:
            key = task['model'], task['variant']
            if key not in merged:
                merged[key] = task
            else:
                merged[key]['indices'].extend(task['indices'])
                merged[key]['seconds'] += task['seconds']
        lane['tasks'] = list(merged.values())
    actual = [(t['model'], t['variant'], i) for l in lanes for t in l['tasks'] for i in t['indices']]
    expected = {(m,v,i) for m in c.SOURCES for v in VARIANTS for i in range(200)}
    require(len(actual) == 8800 and set(actual) == expected, 'source partition')
    return lanes


def freeze(path, value):
    if path.exists():
        require(c.read_json(path) == value, 'refuse to change ' + str(path))
    else:
        c.write_json(path, value)


def prepare():
    parent = check_inputs()
    cached = Path(os.environ.get('ASR_NEMO_CACHE',LAB/'assets/nemo'))/NEMO
    shared = STATE/'nemo'/NEMO
    shared.parent.mkdir(parents=True,exist_ok=True)
    if not shared.exists():
        shutil.copyfile(cached,shared)
    require(c.digest(shared)==c.digest(cached),'NeMo cache changed')
    lanes = schedule()
    print('Generation lane hours by rank', [round(max(l['seconds'] for l in lanes[r*WIDTH:(r+1)*WIDTH])/3600,2) for r in range(NODES)])
    prepare_repeats(parent, lanes)


def prepare_repeats(parent, lanes):
    for name, seed in SEEDS.items():
        folder = STATE / name
        folder.mkdir(parents=True, exist_ok=True)
        validation = folder / 'validation'
        if not validation.exists():
            validation.symlink_to(os.path.relpath(c.RUN/'validation',folder), target_is_directory=True)
        require(validation.resolve() == c.RUN / 'validation', 'validation path')
        proto = {k:parent[k] for k in ['manifest_sha256','samples','source_models','receivers','cohort','calibration','operators','pinned_files']}
        proto.update(study='Common200 robustness repeat', parent_sha256=c.digest(PARENT),
                     seed=seed, base={**c.BASE, 'seed':seed}, groups=GROUPS,
                     repeats='base seed + fixed cohort index', expected=dict(groups=44, source_results=8800, transfer_decodes=105600))
        freeze(folder / 'protocol.json', proto)
        freeze(folder / 'lanes.json', lanes)
        print(name, seed, c.digest(folder/'protocol.json'))


def bind(name):
    folder = STATE / name
    proto = c.read_json(folder / 'protocol.json')
    require(proto['parent_sha256'] == c.digest(PARENT) and proto['groups'] == GROUPS, 'parent')
    require(proto['base'] == {**c.BASE, 'seed':SEEDS[name]}, 'configuration')
    c.RUN = c.REPORT = folder
    c.BASE = proto['base']
    return folder


if __name__ == '__main__':
    prepare()
