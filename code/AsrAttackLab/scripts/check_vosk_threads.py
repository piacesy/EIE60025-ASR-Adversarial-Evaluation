"""Compare validation and execution profiles, without selecting attack outcomes."""
import argparse
import os
import sys
import time

from common200_lib import *
from asr_attack_lab.audio import load_audio
from asr_attack_lab.metrics import normalize

sys.path.insert(0,str(ROOT/'extensions'))
from native_hmm import NativeHmm


def main():
    p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=8);p.add_argument('--all',action='store_true');args=p.parse_args()
    a=NativeHmm('A02');data=rows() if args.all else [r for r in rows() if r['id']=='7176-92135-0017']
    records=[];started=time.time()
    for row in data:
        x=load_audio(row['audio']);texts=[a.decode(x) for _ in range(args.repeats)]
        validation=read_json(RUN/'validation/A02'/f"{row['id']}.json")
        records.append(dict(id=row['id'],texts=texts,stable=len(set(map(normalize,texts)))==1,
                            validation_text=validation['clean_text'],matches_validation=all(normalize(t)==normalize(validation['clean_text']) for t in texts)))
    threads=os.environ['OMP_NUM_THREADS'];dest=RUN/'recovery/vosk-thread-alignment'/f'check-{threads}-threads-{"all" if args.all else "case"}.json'
    record=dict(threads={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},
        records=records,all_stable=all(r['stable'] for r in records),mismatches=sum(not r['matches_validation'] for r in records),
        started_at=started,finished_at=time.time(),script_sha256=digest(__file__),model_metadata=a.metadata())
    write_json(dest,record);print(dest,record['mismatches'],flush=True)


if __name__=='__main__':main()
