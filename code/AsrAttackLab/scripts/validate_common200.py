"""Read-only target/frontend validation; no attack outcome enters cohort selection."""
import argparse
import fcntl
import json
import sys
import time
import traceback

import torch
from common200_lib import *
from asr_attack_lab.audio import load_audio
from asr_attack_lab.metrics import normalize,score
from asr_attack_lab.runner import runtime,spec_for
from asr_attack_lab.seeding import seed_everything
from run_paper_methods import receiver


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);args=p.parse_args()
    device='cpu' if args.model in ['A01','A02'] else args.device
    if device!='cpu':torch.cuda.set_device(torch.device(device))
    seed_everything(BASE['seed'])
    out=RUN/'validation'/args.model;out.mkdir(parents=True,exist_ok=True)
    with (out/'loader.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);a=receiver(args.model,device)
    data=rows(CANDIDATE);results=[]
    for i,r in enumerate(data):
        if i%args.shards!=args.shard:continue
        dest=out/f"{r['id']}.json"
        if dest.exists() and read_json(dest).get('valid'):continue
        seed_everything(BASE['seed']+r['cohort_index'])
        entry=dict(id=r['id'],model=args.model,valid=False,candidate_sha256=digest(CANDIDATE))
        try:
            assert digest(ROOT/r['audio'])==r['audio_sha256']
            x=load_audio(ROOT/r['audio'],device)
            if args.model in ['A01','A02']:
                unknown=a.unknown_words(r['target'])
                if unknown:raise ValueError(f'Unknown target words: {unknown}')
            else:
                a.validate_target(x,r['target']);a.validate_target(x,r['text'])
            text=a.decode(x)
            if normalize(text)==normalize(r['target']) or normalize(r['text'])==normalize(r['target']):
                raise ValueError('Target equals clean/reference transcription')
            entry.update(valid=True,clean_text=text,clean=score(r['text'],text),metadata=a.metadata())
        except Exception as e:entry.update(error=str(e),traceback=traceback.format_exc())
        write_json(dest,entry);results.append(entry)
        print(args.model,i+1,r['id'],entry['valid'],flush=True)
    write_json(out/f'shard-{args.shard}.json',dict(candidate_sha256=digest(CANDIDATE),runtime=runtime(),
        script_sha256=digest(__file__),completed=len(results),finished_at=time.time()))
    if any(not d['valid'] for d in results):raise SystemExit(1)


if __name__=='__main__':main()
