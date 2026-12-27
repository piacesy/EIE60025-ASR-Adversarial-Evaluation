"""Seal only after all 13 systems validate the same 200 inputs and targets."""
from common200_lib import *


def main():
    data=rows(CANDIDATE);assert len(data)==N
    evidence={}
    for mid in RECEIVERS:
        checked=[]
        for r in data:
            p=RUN/'validation'/mid/f"{r['id']}.json";v=read_json(p)
            if not v['valid'] or v['candidate_sha256']!=digest(CANDIDATE):raise ValueError(f'Unvalidated {mid}/{r["id"]}')
            checked.append(dict(id=r['id'],sha256=digest(p)))
        evidence[mid]=checked
    sealed=[dict(r,target_status='validated_all_13_systems') for r in data]
    if MANIFEST.exists() and rows(MANIFEST)!=sealed:raise ValueError('Refusing to replace a different sealed cohort')
    write_jsonl(MANIFEST,sealed)
    write_json(str(MANIFEST)+'.seal.json',dict(models=RECEIVERS,samples=N,manifest_sha256=digest(MANIFEST),
        candidate_sha256=digest(CANDIDATE),target_reference_sha256=digest(TARGETS),validation=evidence))
    print('SEALED',MANIFEST.relative_to(ROOT).as_posix(),digest(MANIFEST),flush=True)


if __name__=='__main__':main()
