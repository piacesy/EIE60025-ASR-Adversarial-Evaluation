"""Freeze optimizer dependencies and data, independently of future Git commits."""
from common200_lib import *


def main():
    seal=read_json(str(MANIFEST)+'.seal.json')
    if seal['manifest_sha256']!=digest(MANIFEST) or seal['samples']!=N:raise ValueError('Invalid cohort seal')
    paths=list((ROOT/'src').rglob('*.py'))+list((ROOT/'extensions').glob('*.py'))
    paths += [ROOT/'scripts'/s for s in ['common200_lib.py','common200_worker.py','multisource_aro.py','run_paper_methods.py']]
    paths += [MANIFEST,Path(str(MANIFEST)+'.seal.json'),TARGETS,CANDIDATE,ROOT/'configs/models.json',
              ROOT/'manifests/smoke5.jsonl',ROOT/'reports/multisource_aro/protocol.json']
    for mid in RECEIVERS:
        env=ROOT.parent/'uvs'/specifications()[mid]['environment']
        paths += [env/'uv.lock',env/'pyproject.toml']
        asset=ROOT/'assets/models'/mid/'asset_revision.json'
        if asset.exists():paths.append(asset)
    for mid in SOURCES:
        paths += [ROOT/'runs/multisource_aro/calibration'/mid/rep/'calibration.json' for rep in REPS]
    paths += [ROOT/'assets/representations'/rep/'asset_revision.json' for rep in REPS]
    teacher=ROOT/'assets/models/B01/teacher/asset_revision.json'
    if teacher.is_file():
        paths.append(teacher)
    protocol=dict(study='Common200',manifest_sha256=digest(MANIFEST),samples=N,seed=20261116,
        expected=counts(),groups=experiments(),pinned_files={p.relative_to(ROOT.parent).as_posix():digest(p) for p in sorted(set(paths))},
        source_models=SOURCES,receivers=RECEIVERS,base=BASE,
        cohort=read_json(REPORT/'selection.json'),
        calibration='Frozen previous 5-utterance development gradient calibration; no Common200 outcome tuning',
        repeats='One fixed seed per utterance (20261116 + fixed cohort index), matched across neural methods',
        query_budget=500,gradient_budget=500,flama='Early stop within 500 gradients; 12 additional scaling trials',
        scaling='Reuse the same untargeted PGD waveform, 12 scaling trials and final saved-file decode',
        metrics=dict(targeted='Normalized exact match to common target text',untargeted='Reference WER strictly above clean WER',
                     wer='Mean per-utterance WER, reported explicitly as macro WER',
                     uncertainty='Paired speaker-cluster bootstrap; 40 clusters, five utterances each; 10000 resamples'),
        independence='Fresh source utterances; 20 speakers overlap previous Common20. Models and methods were already explored.',
        operators='Same qualified native frontends/losses/decoders; frozen eager SRM prefix. CPU CTC/RNNT, TDT path-DP VJP, '
                  'HedgeMamba PyTorch recurrence and the validated S02 zero-cotangent overflow guard retained.',
        batching='Single utterance, no packing; waveform optimized, all model weights frozen; source 2–8 seconds at 16 kHz',
        reporting='Only completed, checksum-verified 200/200 groups qualify as final; incomplete/failing runs remain visible')
    dest=REPORT/'protocol.json'
    if dest.exists() and read_json(dest)!=protocol:raise ValueError('Refusing to replace frozen protocol')
    write_json(dest,protocol);print('FROZEN',digest(dest))


if __name__=='__main__':main()
