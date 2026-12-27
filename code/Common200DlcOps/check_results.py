"""Verify on-disk results and export per-method means of matched groups."""
import csv
import statistics
from aggregate import read_stage, summarize
from audit import export
from plan import STATE, SEEDS, VARIANTS, c, require


def verify():
    out = STATE/'summary'
    complete = c.read_json(out/'complete.json')
    for filename, info in complete['files'].items():
        require(c.digest(out/filename)==info['sha256'],filename)
    seeds = [c.BASE['seed'],*SEEDS.values()]
    require(complete['seeds']==seeds,'seed order')
    records=[]
    source_hashes={}
    for stage in ('source','transfer'):
        key=(lambda d:(d['source'],d['variant'],d['receiver'],int(d['base_seed'])))
        with (out/f'{stage}_by_seed.csv').open(newline='') as f:
            observed={key(d):d for d in csv.DictReader(f)}
        require(len(observed)==3*(44 if stage=='source' else 528),'missing groups')
        metrics = ['target_exact_rate','wer_increase','wer','clean_wer']
        if stage=='source':
            metrics.append('target_cer')
        rows_by_method = {(v,k):[] for v in VARIANTS for k in metrics}
        for seed,folder in zip(seeds,[c.REPORT,STATE/'seed2',STATE/'seed3']):
            groups=read_stage(stage,folder,seed)
            for (m,v,r),raw in groups.items():
                checked=observed[m,v,r,seed]
                for k,val in summarize(stage,raw).items():
                    require(abs(float(checked[k])-val)<1e-10,'group mean')
                if seed!=seeds[0]:
                    for sid,item in raw.items():
                        identity=(seed,m,v,sid)
                        if stage=='source':
                            require(int(item['gradients'])==500,'gradient budget')
                            source_hashes[identity]=item['waveform_sha256']
                        else:
                            require(item['waveform_sha256']==source_hashes[identity],'waveform linkage')
            for v in VARIANTS:
                group=[d for (m,variant,receiver,s),d in observed.items() if variant==v and s==seed]
                require(len(group)==(11 if stage=='source' else 132),'group count')
                for k in metrics:
                    rows_by_method[v,k].append(statistics.fmean(float(d[k]) for d in group))
            del groups
        for (v,k),xs in rows_by_method.items():
            diffs=[x-y for x,y in zip(xs,rows_by_method['PGD-targeted',k])]
            record=dict(stage=stage,method=v,metric=k,n_utterances=200,n_seeds=3,
                        observations_per_seed=2200 if stage=='source' else 26400,
                        seed1=xs[0],seed2=xs[1],seed3=xs[2],
                        mean=statistics.mean(xs),sample_sd=statistics.stdev(xs),
                        mean_delta_vs_pgd=statistics.mean(diffs),paired_sd=statistics.stdev(diffs))
            records.append(record)
            if k==('target_exact_rate' if stage=='source' else 'wer_increase'):
                print(stage,v,[round(f*100,4) for f in xs],round(record['mean']*100,4),round(record['sample_sd']*100,4))
    require(len(source_hashes)==17600,'new sources')
    dest=out/'method_summary.csv'
    export(dest,records)
    result=dict(matched_new_sources=17600,matched_new_transfers=211200,
                total_source=26400,total_transfer=316800,distinct_utterances=200,
                file=dest.name,sha256=c.digest(dest),summary_sha256=c.digest(out/'complete.json'))
    c.write_json(out/'verified.json',result)
    print('VERIFIED',dest.relative_to(STATE.parent).as_posix())


if __name__=='__main__':
    verify()
