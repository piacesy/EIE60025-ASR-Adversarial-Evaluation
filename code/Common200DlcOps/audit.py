"""Check file linkage, protocol and coverage. Export raw observations only."""
import csv
import os
from plan import c, require, GROUPS, NODES
from asr_attack_lab.metrics import normalize


def export(path, data):
    file = path.with_suffix('.tmp')
    with file.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    os.replace(file, path)


def verify_source(g, row, protocol, seed):
    m, v, sid = g['source'],g['variant'],row['id']
    marker = c.read_json(c.case_dir(g,sid)/'verified.json')
    p,res = c.verified_result(g, sid)
    cfg = res['config']
    sig = c.signature(dict(protocol_sha256=protocol,group=g))
    require(marker['fingerprint'] == cfg['fingerprint'] == sig and res['protocol_sha256'] == protocol, 'fingerprint')
    require((res['source_model'],res['variant'],res['id'],res['speaker_id']) == (m,v,sid,row['speaker_id']), 'source key')
    require(res['target'] == row['target'] and res['audio_sha256'] == row['audio_sha256'], 'pair')
    require(cfg['seed']==seed+row['cohort_index'] and res['cohort_index']==row['cohort_index'], 'seed')
    require(all(cfg[k]==val for k,val in c.BASE.items() if k!='seed'), 'budgets')
    require(res['gradient_calls']==500 and res['saved_file_verified'] and res['waveform_audit']['passed'], 'source audit')
    sha = res['waveform_sha256']
    require(c.digest(p.parent/'adversarial.wav')==marker['waveform_sha256']==sha, 'waveform')
    item = dict(source=m, variant=v, direction=cfg['direction'], id=sid, speaker_id=row['speaker_id'],
                target_exact=int(res['target_score']['exact']),untargeted=int(res['untargeted_success']),
                clean_wer=res['clean']['wer'],adversarial_wer=res['adversarial']['wer'],target_cer=res['target_score']['cer'],
                snr_db=res['perturbation']['snr_db'],reference_words=res['clean']['reference_words'],
                clean_word_errors=res['clean']['word_errors'],adversarial_word_errors=res['adversarial']['word_errors'],
                noise_wer=res['noise']['wer'],noise_word_errors=res['noise']['word_errors'],seconds=res['elapsed_seconds'],
                gradients=res['gradient_calls'],queries=0,seed=cfg['seed'],waveform_sha256=sha,result_sha256=marker['result_sha256'])
    return item


def audit_generation(lanes, path, protocol, seed):
    data = c.rows()
    items = []
    for lane in lanes:
        for task in lane['tasks']:
            g = c.group(task['model'],task['variant'])
            for i in task['indices']:
                items.append(verify_source(g, data[i], protocol, seed))
    export(path, items)
    return len(items)


def audit_transfer(rank, path, lookup, protocol):
    items = []
    manifest = c.digest(c.MANIFEST)
    for r in c.rows()[rank::NODES]:
        sid = r['id']
        clean = {m:c.read_json(c.RUN/'validation'/m/(sid+'.json'))['clean_text'] for m in c.RECEIVERS}
        for g in GROUPS:
            mid,v = g['source'],g['variant']
            src = lookup[mid,v,sid]
            for receiver in c.RECEIVERS:
                if receiver==mid:
                    continue
                obj = c.read_json(c.RUN/'transfer'/receiver/mid/v/sid/'result.json')
                require((obj['id'],obj['source_model'],obj['variant'],obj['target_model'])==(sid,mid,v,receiver), 'transfer key')
                require(obj['waveform_sha256']==src['waveform_sha256'] and obj['source_result_sha256']==src['result_sha256'], 'lineage')
                require(obj['protocol_sha256']==protocol and obj['manifest_sha256']==manifest, 'transfer protocol')
                require(normalize(obj['clean_text'])==normalize(clean[receiver]), 'receiver baseline')
                wer,base = obj['reference_score']['wer'],obj['clean']['wer']
                items.append(dict(source=mid,variant=v,receiver=receiver,id=sid,speaker_id=r['speaker_id'],
                                  target_exact=int(obj['target_score']['exact']),clean_wer=base,wer=wer,
                                  wer_increase=wer-base,seed=src['seed'],waveform_sha256=src['waveform_sha256']))
    require(len(items)==105600//NODES, 'transfer coverage')
    export(path,items)
    return len(items)


def combine(root, stage):
    for rank in range(NODES):
        with (root/f'{stage}-{rank}.csv').open() as f:
            yield from csv.DictReader(f)


def source_map(root):
    lookup = {(s['source'],s['variant'],s['id']):s for s in combine(root,'source')}
    require(len(lookup)==8800,'source coverage')
    return lookup
