"""Select a new speaker-balanced cohort and common-vocabulary target recordings."""
import collections
import json
from pathlib import Path
import random
import sys

from common200_lib import *
from asr_attack_lab.metrics import normalize
from asr_attack_lab.seeding import seed_everything


def main():
    seed_everything(20261123)
    if CANDIDATE.exists():raise ValueError('Cohort already exists; do not silently replace it')
    dataset=ROOT / 'datasets'
    test=dataset/'librispeech_testclean/test.jsonl';train=dataset/'librispeech_clean100/train.jsonl'
    old=rows(ROOT/'manifests/Common20TenModels.jsonl');dev=rows(ROOT/'manifests/dev20.jsonl')
    excluded={r['id'] for r in old+dev};used_targets={r['target_source_id'] for r in old+dev}
    pool=[r for r in rows(test) if r['id'] not in excluded and 2<=r['duration']<=8]
    speakers=collections.defaultdict(list)
    for r in pool:speakers[str(r['speaker_id'])].append(r)
    assert len(speakers)==40 and min(map(len,speakers.values()))>=5
    rng=random.Random(20261123);chosen=[]
    for index,speaker in enumerate(sorted(speakers)):
        bins=[[],[],[]]
        for r in speakers[speaker]:bins[min(2,int((r['duration']-2)/2))].append(r)
        for b in bins:rng.shuffle(b)
        for k in range(5):
            desired=(index+k)%3
            selected=next(bins[(desired+j)%3] for j in range(3) if bins[(desired+j)%3])
            chosen.append(dict(selected.pop()))
    rng.shuffle(chosen)
    sys.path.insert(0,str(ROOT/'extensions'))
    from native_hmm import NativeHmm
    hmm=[NativeHmm(mid) for mid in ['A01','A02']]
    candidates=[r for r in rows(train) if r['id'] not in used_targets and 4<=len(normalize(r['text']).split())<=8]
    rng.shuffle(candidates)
    available=[];excluded_oov=0
    for r in candidates:
        text=normalize(r['text'])
        if any(a.unknown_words(text) for a in hmm):excluded_oov+=1;continue
        available.append(dict(r,target=text))
    refs={}
    for i,r in enumerate(chosen):
        # Conservative character-length screen; actual model token/length checks follow.
        cap=max(20,int(r['duration']*25)-6)
        index=next(k for k,t in enumerate(available) if len(t['target'])<=cap and t['target']!=normalize(r['text']))
        target=available.pop(index);rp=test.parent/r['audio'];tp=train.parent/target['audio']
        r.update(audio=rp.relative_to(ROOT).as_posix(),audio_sha256=digest(rp),target=target['target'],target_source_id=target['id'],
            target_source_split='train.clean.100',split='test',cohort_index=i,target_status='pending_common_validation')
        refs[target['id']]={k:v for k,v in target.items() if k!='target'}
        refs[target['id']].update(audio=tp.relative_to(ROOT).as_posix(),audio_sha256=digest(tp))
    assert len(chosen)==N and len({r['id'] for r in chosen})==N and len({r['audio_sha256'] for r in chosen})==N
    write_jsonl(CANDIDATE,chosen);write_json(TARGETS,refs)
    provenance=dict(seed=20261123,source_index=test.relative_to(ROOT).as_posix(),source_index_sha256=digest(test),
        target_index=train.relative_to(ROOT).as_posix(),target_index_sha256=digest(train),candidate_sha256=digest(CANDIDATE),
        target_reference_sha256=digest(TARGETS),samples=N,speakers=40,samples_per_speaker=5,
        duration_bins=[sum(2+2*i<=r['duration']<(4+2*i if i<2 else 8.0001) for r in chosen) for i in range(3)],
        selection='Five clips per speaker, cyclic duration strata, fixed random order; exclude prior Common20 audio IDs',
        old_audio_overlap=0,old_speaker_overlap=len({r['speaker_id'] for r in old}&{r['speaker_id'] for r in chosen}),
        target_rule='4–8 words from train-clean-100; unique target recording per input; both HMM lexicons accept all words',
        target_oov_exclusions=excluded_oov,source_selection_uses_attack_outcomes=False,
        source_selection_uses_clean_correctness=False,expected=counts())
    write_json(REPORT/'selection.json',provenance)
    print(json.dumps(provenance,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
