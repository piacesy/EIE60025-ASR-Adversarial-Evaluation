"""Recompute the paper's paired analyses from the archived CSVs (NumPy)."""
import csv
import gzip
from collections import Counter, defaultdict
from itertools import groupby, zip_longest
import json
import math
import random
import tempfile
from pathlib import Path
from statistics import fmean, stdev
import numpy as np

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / 'outputs'
PAPER = OUT / 'paper'
PROTOCOL = json.loads((BASE/'data/protocol.json').read_text(encoding='utf-8'))
SEEDS = PROTOCOL['base_seeds']
METHODS = PROTOCOL['variants']
SOURCES = PROTOCOL['sources']
RECEIVERS = PROTOCOL['receivers']


def records(path):
    with path.open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def write(folder, name, rows):
    with (folder/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def comparisons(folder=PAPER):
    """Keep all source/receiver/seed repeats within each resampled speaker."""
    paired = []
    counts = []
    matrix = []
    duration = []
    conditional = []
    cohort = {r['id']: r for r in records(BASE/'data/test_pairs.csv')}
    groups = {'[2,4)': [], '[4,6)': [], '[6,8]': [], 'all': list(cohort)}
    for uid, meta in cohort.items():
        t = float(meta['duration'])
        assert 2 <= t <= 8
        groups['[2,4)' if t < 4 else '[4,6)' if t < 6 else '[6,8]'].append(uid)
    clean, initial, saved = defaultdict(list), defaultdict(list), defaultdict(list)
    source_results = {}
    by_source_hit = defaultdict(list)
    transfers_hit = Counter()
    rng = np.random.default_rng(20261123)
    indices = rng.integers(0,40,size=(10000,40))
    index = {r['id']:r['speaker_id'] for r in records(BASE/'data/test_pairs.csv')}
    speakers = sorted(set(index.values()))
    assert len(speakers)==40 and set(Counter(index.values()).values())=={5}
    for stage,metric in [('source','target_exact'),('transfer','wer_increase')]:
        # Pair by utterance and by ordered model pair within each seed.
        grids = []
        hits = {v:Counter() for v in METHODS}
        worse = Counter()
        exact = Counter()
        cells = defaultdict(list)
        for s in SEEDS:
            values = {v:{} for v in METHODS}
            for r in records(OUT/'observations'/str(s)/(stage+'_observations.csv')):
                v = r['variant']
                k = (r['id'],r['source'],r.get('receiver',''))
                assert r['speaker_id']==index[k[0]] and k not in values[v]
                values[v][k]=float(r[metric])
                hits[v][k]+=int(r['target_exact'])
                exact[v]+=int(r['target_exact'])
                if stage=='transfer':
                    success, digest = source_results[s, v, k[0], k[1]]
                    assert digest == r['waveform_sha256']
                    by_source_hit[v, success].append(float(r['wer_increase']))
                    transfers_hit[v, success] += int(r['target_exact'])
                    worse[v]+=int(float(r['wer_increase'])>0)
                    cells[(v,k[1],k[2])].append(float(r['wer_increase']))
                else:
                    source_results[s, v, k[0], k[1]] = (int(r['target_exact']), r['waveform_sha256'])
                    clean[v, k[0]].append(float(r['clean_wer']))
                    initial[v, k[0]].append(float(r['noise_wer']))
                    saved[v, k[0]].append(float(r['adversarial_wer']))
            keys=sorted(values[METHODS[0]])
            assert all(sorted(x)==keys for x in values.values())
            if grids:
                assert keys==reference
            reference=keys
            grids.append(np.asarray([[values[v][k] for k in keys] for v in METHODS]))
        data=np.stack(grids,axis=0) # seed, method, paired observation
        who=np.array([index[k[0]] for k in reference])
        by_speaker=np.stack([data[:,:,who==sp].mean(axis=(0,2)) for sp in speakers])
        for i,v in enumerate(METHODS):
            observed=data[:,i,:].mean(axis=1)
            if stage == 'source':
                for label, ids in groups.items():
                    n = len(ids) * len(SOURCES) * len(SEEDS)
                    successes = sum(hits[v][uid, src, ''] for uid in ids for src in SOURCES)
                    def avg(tbl):
                        return fmean(w for uid in ids for w in tbl[v, uid])
                    duration.append(dict(method=v, duration_s=label, n_utterances=len(ids),
                        n_speakers=len({index[uid] for uid in ids}),
                        mean_duration_s=fmean(float(cohort[uid]['duration']) for uid in ids),
                        mean_source_words=fmean(len(cohort[uid]['text'].split()) for uid in ids),
                        mean_target_words=fmean(len(cohort[uid]['target'].split()) for uid in ids),
                        n_observations=n, target_exact=successes, hit_rate=successes/n,
                        clean_wer=avg(clean), noise_wer=avg(initial), saved_wer=avg(saved)))
            else:
                for success in (0, 1):
                    deltas = by_source_hit[v, success]
                    n = sum(hit == success for (s, variant, uid, m), (hit, _) in source_results.items()
                            if variant == v)
                    assert len(deltas) == n * (len(RECEIVERS)-1)
                    conditional.append(dict(method=v, source_exact=success, source_n=n,
                        transfer_n=len(deltas), transfer_exact=transfers_hit[v, success],
                        delta_wer_pp=100*fmean(deltas)))
            counts.append(dict(stage=stage,method=v,n_pairs_per_seed=len(reference),
                               hit_total=exact[v],wer_rise_total=worse[v] if stage=='transfer' else '',
                               discordant_across_seeds=sum(0<t<3 for t in hits[v].values()),
                               hit_all_seeds=sum(t==3 for t in hits[v].values()),
                               hit_no_seeds=sum(t==0 for t in hits[v].values()),
                               mean=fmean(observed),sd=stdev(observed)))
            if i==0:
                continue
            diffs=100*(by_speaker[:,i]-by_speaker[:,0])
            boot=diffs[indices].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            per_seed=(data[:,i,:]-data[:,0,:]).mean(axis=1)*100
            paired.append(dict(stage=stage,metric=metric,method=v,baseline=METHODS[0],
                               delta_pp=fmean(diffs),lower95_pp=lo,upper95_pp=hi,
                               seed1_pp=per_seed[0],seed2_pp=per_seed[1],seed3_pp=per_seed[2],
                               n_speakers=40,n_bootstrap=10000,bootstrap_seed=20261123))
        if stage=='transfer':
            for (v,m,r),observations in sorted(cells.items()):
                assert len(observations)==600
                matrix.append(dict(method=v,source=m,receiver=r,n=len(observations),
                                   delta_wer_pp=100*fmean(observations),
                                   difference_vs_pgd_pp=100*(fmean(observations)-fmean(cells[METHODS[0],m,r]))))
    write(folder,'speaker_paired_ci.csv',paired)
    write(folder,'repeated_outcomes.csv',counts)
    write(folder,'receiver_matrix.csv',matrix)
    write(folder,'duration_breakdown.csv', duration)
    write(folder,'conditional_transfer.csv', conditional)


def curves(folder=PAPER):
    """For each saved decoding checkpoint, count cases that have hit by that step."""
    totals=Counter()
    cases=Counter()
    with gzip.open(OUT/'curves/decode_checkpoints.csv.gz','rt',encoding='utf-8',newline='') as f:
        for key,group in groupby(csv.DictReader(f),lambda r:(r['base_seed'],r['source'],r['variant'],r['id'])):
            success=False
            _,_,v,_=key
            steps=[]
            for r in group:
                t=int(r['step'])
                success=success or int(r['target_exact'])==1
                totals[v,t]+=int(success)
                steps.append(t)
            assert steps==[-1,*range(0,501,25)]
            cases[v]+=1
    result=[]
    for v in METHODS:
        assert cases[v]==6600
        for step in [-1,*range(0,501,25)]:
            result.append(dict(method=v,step=step,n=cases[v],cumulative_hits=totals[v,step],
                               cumulative_rate=totals[v,step]/cases[v]))
    write(folder,'cumulative_hits.csv',result)


def compare_table(path):
    def same(x, y):
        if x == y:
            return True
        try:
            return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False

    count = 0
    for line, (row, ref) in enumerate(zip_longest(records(path), records(PAPER/path.name)), 2):
        if row is None or ref is None or row.keys() != ref.keys():
            raise ValueError(f'{path.name} differs in row count or columns at line {line}')
        for k in row:
            if not same(row[k], ref[k]):
                raise ValueError(f'{path.name} line {line}, {k}: {row[k]} != {ref[k]}')
        count += 1
    print(f'{path.name}: {count} rows matched')


def reproduce():
    random.seed(20261123)
    np.random.seed(20261123)
    build = BASE / 'build'
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as folder:
        temp = Path(folder)
        comparisons(temp)
        curves(temp)
        tables = sorted(temp.glob('*.csv'))
        if len(tables) != 6:
            raise ValueError('Expected six analysis tables')
        for path in tables:
            compare_table(path)
        target = build / 'paper'
        target.mkdir(exist_ok=True)
        for path in tables:
            path.replace(target/path.name)
    print('Verified and rebuilt six paper tables in build/paper/.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Please run without -O or -OO to retain consistency checks.')
    PAPER.mkdir(exist_ok=True)
    comparisons()
    curves()
