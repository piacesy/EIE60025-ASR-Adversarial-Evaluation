"""Freeze existing results and render the course report's tables and vector figures."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

MODELS = {
    'A01': 'PocketSphinx', 'A02': 'Vosk', 'A03': 'wav2vec2', 'A04': 'Whisper',
    'A05': 'Conformer RNN-T', 'A06': 'Parakeet TDT', 'A07': 'ESPnet CTC/Att.',
    'A08': 'Paraformer', 'A09': 'Mask-CTC', 'A10': 'Qwen3-ASR',
    'B01': 'HedgeMamba', 'S01': 'WeNet U2++', 'S02': 'Zipformer',
}


def load(p):
    return json.loads(p.read_text())


def freeze(repo, report):
    data = report / 'data'
    data.mkdir(parents=True, exist_ok=True)
    names = ['results.json', 'first_round_summary.json', 'first_round_transfer.csv',
             'first_round_completion.json', 'source_revisions.json', 'zipformer_gradient_repair.json']
    for name in names:
        shutil.copy2(repo / 'reports' / name, data / name)
    shutil.copy2(repo / 'manifests/Common20TenModels.jsonl', data / 'test20.jsonl')
    metadata, curves, examples, hmm = {}, {}, [], {}
    for p in sorted((repo / 'runs/formal').glob('*/*/*/targeted/result.json')):
        r = load(p); mid = p.parents[3].name
        assert r['status'] == 'completed' and r['saved_file_verified']
        # Keep exact evaluated model identity, without stale candidate status fields.
        metadata[mid] = {k: v for k, v in r['config']['metadata'].items()
                         if k not in ['blocker', 'original_candidate', 'unused_checkpoint_keys', 'local_path']}
        candidates = [json.loads(s) for s in (p.parent / 'candidates.jsonl').read_text().splitlines()]
        first = min((max(0, c['step']) for c in candidates if c['key'][0] == 0), default=None)
        assert (first is not None) == r['target_score']['exact']
        curves.setdefault(mid, []).append({'id': r['id'], 'first_exact_step': first})
        if (mid, r['id']) in [('A10', '1188-133604-0010'), ('A08', '1089-134686-0029')]:
            examples.append({k: r[k] for k in ['id', 'reference', 'target', 'clean_text', 'adversarial_text',
                                               'target_score', 'perturbation', 'best_step']} | {'model_id': mid})
    import sys
    sys.path.insert(0, str(repo / 'src'))
    from asr_attack_lab.metrics import score
    for mid in ['A01', 'A02']:
        rows = [load(p) for p in (repo / 'runs/query/formal' / mid).glob('*/*/targeted/result.json')]
        metadata[mid] = {k: v for k, v in rows[0]['config']['metadata'].items() if k != 'model_path'}
        hmm[mid] = {'n': len(rows), 'target_cer_improved': sum(r['target_score']['cer'] < score(r['target'], r['clean_text'])['cer'] for r in rows)}
    files = {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in names + ['test20.jsonl']}
    payload = {'created_at': datetime.now(timezone.utc).isoformat(), 'model_metadata': metadata,
               'targeted_first_hits': curves, 'examples': examples, 'hmm_target_progress': hmm,
               'repository_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
               'input_sha256': files}
    (data / 'report_inputs.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def render(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    import numpy as np
    data, figdir, tables = report / 'data', report / 'figures', report / 'tables'
    figdir.mkdir(exist_ok=True); tables.mkdir(exist_ok=True)
    snapshot, summary, inputs = (load(data / name) for name in ['results.json', 'first_round_summary.json', 'report_inputs.json'])
    groups = {(g['model_id'], g['direction']): g for g in snapshot['groups']}
    assert all(g['complete'] for g in groups.values())
    mids = [m for m in MODELS if groups[(m, 'targeted')]['method'] == 'PGD']
    assert sum(groups[(m, 'targeted')]['successes'] for m in mids) == 127
    assert sum(groups[(m, 'untargeted')]['successes'] for m in mids) == 219
    assert summary['transfer_all']['n'] == 2640 and summary['transfer_all']['targeted_hits'] == 0

    def write_rows(name, rows):
        (tables / name).write_text('\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows) + '\n')

    write_rows('whitebox.tex', [[m, f"{groups[(m,'targeted')]['successes']}/20", f"{groups[(m,'targeted')]['success_rate']*100:.1f}",
                               f"{groups[(m,'untargeted')]['successes']}/20", f"{groups[(m,'untargeted')]['clean_wer']*100:.1f}",
                               f"{summary['pgd_random_initialization'][m]['noise_wer']*100:.1f}",
                               f"{groups[(m,'untargeted')]['adversarial_wer']*100:.1f}"] for m in mids])
    write_rows('hmm.tex', [[m, f"{groups[(m,'targeted')]['successes']}/{groups[(m,'targeted')]['n']}",
                         f"{groups[(m,'untargeted')]['successes']}/20", f"{groups[(m,'untargeted')]['clean_wer']*100:.1f}",
                         f"{groups[(m,'untargeted')]['adversarial_wer']*100:.1f}",
                         f"{inputs['hmm_target_progress'][m]['target_cer_improved']}/{inputs['hmm_target_progress'][m]['n']}"] for m in ['A01','A02']])
    write_rows('transfer.tex', [[m, r['n'], f"{r['wer_worse']}/{r['n']}", f"{r['clean_wer']*100:.1f}",
                              f"{r['transferred_wer']*100:.1f}", f"{r['delta_wer']*100:+.1f}"]
                             for m,r in summary['transfer_by_receiver'].items()])
    write_rows('runtime.tex', [[m, f"{groups[(m,'targeted')]['median_seconds']:.1f}", f"{groups[(m,'untargeted')]['median_seconds']:.1f}",
                              f"{groups[(m,'targeted')]['median_snr_db_nonzero_perturbations']:.2f}",
                              f"{groups[(m,'untargeted')]['median_snr_db_nonzero_perturbations']:.2f}",
                              f"{groups[(m,'targeted')]['zero_perturbations']}/{groups[(m,'untargeted')]['zero_perturbations']}"] for m in MODELS])
    write_rows('efficiency.tex', [[m, f"{groups[(m,'targeted')]['median_seconds']:.1f}", f"{groups[(m,'untargeted')]['median_seconds']:.1f}",
                                 f"{groups[(m,'targeted')]['median_snr_db_nonzero_perturbations']:.2f}",
                                 f"{groups[(m,'untargeted')]['median_snr_db_nonzero_perturbations']:.2f}"] for m in MODELS])
    write_rows('intervals.tex', [[m, f"{groups[(m,'targeted')]['success_rate']*100:.1f}",
                                f"{groups[(m,'targeted')]['success_wilson95'][0]*100:.1f}--{groups[(m,'targeted')]['success_wilson95'][1]*100:.1f}"] for m in mids])
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42, 'ps.fonttype':42,
                         'axes.labelsize':10, 'savefig.dpi':180})
    labels = [m + '  ' + MODELS[m] for m in mids]
    y = np.arange(len(mids))
    rates = np.array([groups[(m,'targeted')]['success_rate']*100 for m in mids])
    ci = np.array([groups[(m,'targeted')]['success_wilson95'] for m in mids])*100
    fig,ax = plt.subplots(figsize=(7.4,4.4),layout='constrained')
    ax.barh(y,rates,color=['#236b91' if m=='A10' else '#63899e' for m in mids],height=.65)
    ax.errorbar(rates,y,xerr=np.maximum(0,np.stack([rates-ci[:,0],ci[:,1]-rates])),fmt='none',ecolor='#253b46',capsize=3,lw=1)
    ax.set(yticks=y,yticklabels=labels,xlim=(0,120),xticks=np.arange(0,101,20),xlabel='Targeted exact-match rate (%)')
    for i,m in enumerate(mids): ax.text(104,i,f"{groups[(m,'targeted')]['successes']}/20",va='center',fontsize=9)
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    save(fig,figdir,'targeted_success')

    fig,ax=plt.subplots(figsize=(7.4,4.6),layout='constrained')
    for offset,key,label,color in [(-.24,'clean_wer','Clean','#63899e'),(0,'noise_wer','Random initialization','#cfaa54'),(.24,'adversarial_wer','Untargeted PGD','#b85a57')]:
        vals=[summary['pgd_random_initialization'][m][key]*100 for m in mids]
        ax.barh(y+offset,vals,height=.23,color=color,label=label)
    ax.set(yticks=y,yticklabels=labels,xlabel='Corpus WER (%)',xlim=(0,180));ax.invert_yaxis()
    ax.legend(loc='lower right',fontsize=8,frameon=False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    save(fig,figdir,'wer_comparison')

    targets=list(MODELS);arr=np.full((len(mids),len(targets)),np.nan)
    for r in summary['transfer_pairs']: arr[mids.index(r['source']),targets.index(r['target'])]=100*r['delta_wer']
    assert np.nanmin(arr) >= 0
    cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('#e5e7eb')
    fig,ax=plt.subplots(figsize=(7.7,5.3),layout='constrained')
    im=ax.imshow(arr,cmap=cmap,norm=Normalize(vmin=0,vmax=45),aspect='auto')
    ax.set(xticks=range(len(targets)),xticklabels=targets,yticks=range(len(mids)),yticklabels=mids,
           xlabel='Receiving model',ylabel='Source model (targeted audio)')
    for i in range(len(mids)):
        for j in range(len(targets)):
            if np.isfinite(arr[i,j]): ax.text(j,i,f'{arr[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if abs(arr[i,j])>27 else '#19232b')
            else: ax.text(j,i,'—',ha='center',va='center',fontsize=8,color='#6b7280')
    fig.colorbar(im,ax=ax,shrink=.85,label='WER increase (percentage points)')
    save(fig,figdir,'transfer_delta_wer')

    steps=[0]+list(range(25,501,25));curves={}
    for m,rr in inputs['targeted_first_hits'].items():
        curves[m]=[sum(r['first_exact_step'] is not None and r['first_exact_step']<=s for r in rr)/len(rr)*100 for s in steps]
        assert curves[m][-1]==groups[(m,'targeted')]['success_rate']*100
    fig,ax=plt.subplots(figsize=(7.4,3.8),layout='constrained')
    for m,color in zip(['A03','A04','A08','A10','S01','S02'],['#63899e','#b85a57','#c0933d','#2463b0','#4f8a65','#8765a3']):
        ax.plot(steps,curves[m],label=m+' '+MODELS[m],color=color,lw=1.6,marker='o',markersize=2.5,markevery=4)
    ax.set(xlabel='PGD steps',ylabel='Cumulative exact-match rate (%)',xlim=(0,500),ylim=(-2,105))
    ax.grid(alpha=.2);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncols=3,fontsize=8,frameon=False)
    save(fig,figdir,'targeted_progress')
    (data/'targeted_progress.json').write_text(json.dumps({'steps':steps,'rates_percent':curves},indent=2)+'\n')
    print('Rendered 4 vector figures, 6 tables; all counts agree with the frozen results.')
    print('Progress at 100 / 250 / 500 steps:', {m:[curves[m][steps.index(s)] for s in [100,250,500]] for m in ['A03','A04','A08','A10','S01','S02']})


def save(fig,directory,name):
    import matplotlib.pyplot as plt
    fig.savefig(directory/(name+'.pdf'),bbox_inches='tight',metadata={'Creator':'AsrAttackLab; matplotlib'})
    fig.savefig(directory/(name+'.png'),bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--refresh-from',type=Path,help='Freeze input data from an AsrAttackLab checkout before rendering')
    args=parser.parse_args();report=args.report_dir.resolve();report.mkdir(parents=True,exist_ok=True)
    if args.refresh_from: freeze(args.refresh_from.resolve(),report)
    render(report)
