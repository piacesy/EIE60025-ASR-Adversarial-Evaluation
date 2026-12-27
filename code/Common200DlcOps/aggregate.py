"""Build matched raw three-seed diagnostics after the two DLC jobs finalize."""
from collections import defaultdict
import csv
import statistics
from plan import SEEDS, STATE, VARIANTS, GROUPS, c, require
from audit import export

BASELINE = {'source':'c7daa6d390a59421c1aec7a0a64e8e18315b5043946257ba62b05c3eb7b6fdf5',
            'transfer':'1cbaa7ab1674284d4770fc40062435684f228c403a37695938621578c03b7d1e'}
DATA = {r['id']: r for r in c.rows()}


def read_stage(stage, folder, seed):
    filename = stage + '_observations.csv'
    path = folder/filename
    if folder == c.REPORT:
        receipt = c.read_json(folder/'completion.json')
        if 'observations' in receipt:
            require(receipt['status']=='completed' and receipt['protocol']==c.digest(folder/'protocol.json'), 'base receipt')
            expected = receipt['observations'][stage]
        else:
            expected = BASELINE[stage]  # original experiment archive
    else:
        receipt = c.read_json(folder/'complete.json')
        require(receipt['seed']==seed and receipt['protocol']==c.digest(folder/'protocol.json'), 'seed receipt')
        expected = receipt['files'][filename]['sha256']
    require(c.digest(path)==expected, 'observation checksum')
    groups = defaultdict(dict)
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['variant'] not in VARIANTS:
                continue
            m,v,sid = row['source'],row['variant'],row['id']
            receiver = row.get('receiver','')
            key = (m,v,receiver)
            require(m in c.SOURCES and row['speaker_id']==str(DATA[sid]['speaker_id']), 'cohort mismatch')
            if stage=='transfer':
                require(receiver in c.RECEIVERS and receiver!=m,'receiver')
            if folder!=c.REPORT:
                require(int(row['seed'])==seed+DATA[sid]['cohort_index'],'seed mismatch')
            require(sid not in groups[key],'duplicate observation')
            groups[key][sid] = row
    require(len(groups)==(44 if stage=='source' else 528),'incomplete grid')
    require(all(d.keys()==DATA.keys() for d in groups.values()),'unmatched utterances')
    return groups


def summarize(stage,raw):
    x = list(raw.values())
    avg = lambda k: statistics.fmean(float(s[k]) for s in x)
    vals = dict(target_exact_rate=avg('target_exact'),clean_wer=avg('clean_wer'))
    if stage=='source':
        vals.update(target_cer=avg('target_cer'),wer=avg('adversarial_wer'),wer_increase=avg('adversarial_wer')-avg('clean_wer'))
    else:
        vals.update(wer=avg('wer'),wer_increase=avg('wer_increase'))
    return vals


def aggregate():
    output = STATE/'summary'
    output.mkdir(exist_ok=True)
    seeds = [c.BASE['seed'], *SEEDS.values()]
    folders = [c.REPORT,*[STATE/k for k in SEEDS]]
    files = {}
    for stage in ('source','transfer'):
        runs = [read_stage(stage,f,s) for f,s in zip(folders,seeds)]
        records, measures, pairs = [],[],[]
        for key in sorted(runs[0]):
            m,v,recv = key
            info = dict(source=m,variant=v,receiver=recv,n_utterances=200)
            vals = [summarize(stage,r[key]) for r in runs]
            for seed,val in zip(seeds,vals):
                records.append(dict(info,base_seed=seed,**val))
            flips = sum(len({r[key][sid]['target_exact'] for r in runs})>1 for sid in DATA)
            for k in vals[0]:
                xs = [val[k] for val in vals]
                measures.append(dict(info,metric=k,mean=statistics.mean(xs),sample_sd=statistics.stdev(xs),
                                     minimum=min(xs),maximum=max(xs),target_exact_changed=flips))
            if v!='PGD-targeted':
                baseline = [summarize(stage,r[m,'PGD-targeted',recv]) for r in runs]
                for k in vals[0]:
                    diff = [x[k]-b[k] for x,b in zip(vals,baseline)]
                    pairs.append(dict(info,metric=k,seed1=diff[0],seed2=diff[1],seed3=diff[2],
                                      mean_delta=statistics.mean(diff),sample_sd_delta=statistics.stdev(diff)))
        for name,data in [('by_seed',records),('stability',measures),('paired_delta',pairs)]:
            p = output/f'{stage}_{name}.csv'
            export(p,data)
            files[p.name] = dict(count=len(data),sha256=c.digest(p))
        del runs
    c.write_json(output/'complete.json',dict(seeds=seeds,source=26400,transfer=316800,files=files))
    print('SUMMARY_COMPLETE',output.relative_to(STATE.parent).as_posix(),flush=True)


if __name__ == '__main__':
    aggregate()
