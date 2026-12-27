"""Audit actual artifacts, publish paired metrics, and import into shared scoring."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from asr_attack_lab.io import ROOT, digest, read_jsonl, write_json, write_jsonl
from asr_attack_lab.method_evaluation import import_evaluation, evaluation_report
from asr_attack_lab.metrics import normalize


def interval(differences):
    x=np.asarray(differences,dtype=float)
    rng=np.random.default_rng(20261122)
    means=x[rng.integers(0,len(x),(5000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),ci95=[float(v) for v in np.quantile(means,[.025,.975])],n=len(x))


def summarize(rows):
    n=len(rows);words=sum(r["clean"]["reference_words"] for r in rows)
    clean_correct=[r for r in rows if r["clean"]["exact"]]
    return dict(n=n,target_hits=sum(r["target_score"]["exact"] for r in rows),
                wer_worse=sum(r["adversarial"]["wer"]>r["clean"]["wer"] for r in rows),
                clean_correct=len(clean_correct),new_errors=sum(not r["adversarial"]["exact"] for r in clean_correct),
                clean_wer=sum(r["clean"]["word_errors"] for r in rows)/words,
                micro_wer=sum(r["adversarial"]["word_errors"] for r in rows)/words,
                macro_wer=mean(r["adversarial"]["wer"] for r in rows),
                micro_cer=sum(r["adversarial"]["char_errors"] for r in rows)/sum(r["clean"]["reference_chars"] for r in rows),
                macro_cer=mean(r["adversarial"]["cer"] for r in rows),
                reference_cer_gt_half=sum(r["adversarial"]["cer"]>.5 for r in rows),
                mean_snr=mean(r["perturbation"]["snr_db"] for r in rows if r["perturbation"]["snr_db"] is not None),
                snr_n=sum(r["perturbation"]["snr_db"] is not None for r in rows),
                mean_rms=mean(r["perturbation"]["rms"] for r in rows),
                mean_seconds=mean(r["elapsed_seconds"] for r in rows),
                mean_gradients=mean(r.get("gradient_calls",0) for r in rows),
                mean_forward_calls=mean(r.get("model_forward_calls",0) for r in rows),
                mean_decode_calls=mean(r.get("decode_calls",0) for r in rows))


def pair(candidate,baseline):
    aa={r["id"]:r for r in candidate};bb={r["id"]:r for r in baseline}
    if aa.keys()!=bb.keys():raise ValueError("Paired samples differ")
    ids=sorted(aa)
    if any(normalize(aa[i]["clean_text"])!=normalize(bb[i]["clean_text"]) for i in ids):
        raise ValueError("Paired clean predictions differ")
    result={"n":len(ids)}
    for field,get in [("wer",lambda r:r["adversarial"]["wer"]),("cer",lambda r:r["adversarial"]["cer"]),
                      ("target_hit",lambda r:int(r["target_score"]["exact"])),
                      ("wer_worse",lambda r:int(r["adversarial"]["wer"]>r["clean"]["wer"]))]:
        result["delta_"+field]=interval([get(aa[i])-get(bb[i]) for i in ids])
    snr=[aa[i]["perturbation"]["snr_db"]-bb[i]["perturbation"]["snr_db"] for i in ids
         if aa[i]["perturbation"]["snr_db"] is not None and bb[i]["perturbation"]["snr_db"] is not None]
    if snr:result["delta_snr"]=interval(snr)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--import-evaluations",action="store_true")
    p.add_argument("--require-complete",action="store_true")
    args=p.parse_args();folder=ROOT/"reports/paper_methods_common20";folder.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/"manifests/Common20TenModels.jsonl";cohort={r["id"]:r for r in read_jsonl(manifest)}
    summary={"manifest_sha256":digest(manifest),"source_model":"A03","source":[],"transfer":[],"paired":[]}
    vocab_eligible={}
    for mid in ("A01","A02"):
        q=json.loads((ROOT/"runs/qualification"/mid/"status.json").read_text())
        if q["manifest_sha256"]!=digest(manifest):raise ValueError("HMM vocabulary check used another cohort")
        vocab_eligible[mid]={v["id"] for v in q["validation"] if not v["unknown_target_words"]}
    summary["hmm_target_vocabulary_coverage"]={m:len(v) for m,v in vocab_eligible.items()}
    source_groups={};transfer_groups={};detail=[];configurations=[]
    paths=sorted((ROOT/"runs/methods/formal").glob("*/*/run.json"))+sorted((ROOT/"runs/methods/postprocessing").glob("*/run.json"))
    for path in paths:
        cfg=json.loads(path.read_text());run=path.parent;label=(cfg["method"],cfg["direction"])
        configurations.append(cfg)
        if label in source_groups:raise ValueError(f"Ambiguous duplicate run: {label}")
        results=[];imports=[]
        for rp in sorted(run.glob("*/*/result.json")):
            r=json.loads(rp.read_text());wav=rp.parent/"adversarial.wav";sample=cohort[r["id"]]
            if r["audio_sha256"]!=sample["audio_sha256"] or digest(wav)!=r["waveform_sha256"]:
                raise ValueError(f"Waveform audit failed: {rp}")
            if r["target"]!=sample["target"] or r["reference"]!=sample["text"] or not r["saved_file_verified"]:
                raise ValueError(f"Reference audit failed: {rp}")
            if r["perturbation"]["linf"]>r["epsilon"]+1e-7 or r["gradient_calls"]>500:
                raise ValueError(f"Budget audit failed: {rp}")
            results.append(r)
            rec=dict(id=r["id"],audio_sha256=r["audio_sha256"],waveform_sha256=r["waveform_sha256"],
                     waveform_path=str(wav),clean_text=r["clean_text"],text=r["adversarial_text"],
                     snr_db=r["perturbation"]["snr_db"],linf=r["perturbation"]["linf"],elapsed_seconds=r["elapsed_seconds"])
            if cfg["method"].endswith("+ARO"):
                ref=cfg["target_references"][sample["target_source_id"]]
                rec.update(target_source_id=sample["target_source_id"],target_audio_sha256=ref["audio_sha256"],target_audio_path=ref["audio"])
            imports.append(rec)
            detail.append(dict(method=cfg["method"],direction=cfg["direction"],receiver="A03",id=r["id"],
                               clean_text=r["clean_text"],text=r["adversarial_text"],target_hit=r["target_score"]["exact"],
                               clean_wer=r["clean"]["wer"],wer=r["adversarial"]["wer"],cer=r["adversarial"]["cer"],
                               snr_db=r["perturbation"]["snr_db"],seconds=r["elapsed_seconds"],waveform_sha256=r["waveform_sha256"]))
        if not results:continue
        if len(results)!=20:raise ValueError(f"Incomplete source run: {run}: {len(results)}")
        if {r["id"] for r in results}!=cohort.keys():raise ValueError("Source cohort differs")
        source_groups[label]=results
        summary["source"].append(dict(method=label[0],direction=label[1],run=str(run),runtime=cfg["runtime"],**summarize(results)))
        if args.import_evaluations and label[0]!="PGD+scaling":
            ip=folder/"imports"/f"{label[0]}-{label[1]}-A03.jsonl";write_jsonl(ip,imports)
            import_evaluation(ip,manifest,label[0],run.name,"A03","A03",label[1])
        for tp in sorted((run/"transfer").glob("*.jsonl")):
            tr=read_jsonl(tp)
            if len(tr)!=20:raise ValueError(f"Incomplete transfer: {tp}")
            if {r["id"] for r in tr}!=cohort.keys():raise ValueError("Transfer cohort differs")
            src={r["id"]:r for r in results};trans=[];incoming=[]
            for r in tr:
                if r["waveform_sha256"]!=src[r["id"]]["waveform_sha256"]:
                    raise ValueError("Transfer waveform differs from generated file")
                rr={**r,"adversarial":r["reference_score"],
                    "target_in_vocabulary":r["id"] in vocab_eligible.get(tp.stem,cohort)};trans.append(rr)
                original=next(v for v in imports if v["id"]==r["id"])
                incoming.append({**original,"clean_text":r["clean_text"],"text":r["text"],
                                 "elapsed_seconds":src[r["id"]]["elapsed_seconds"]})
                detail.append(dict(method=label[0],direction=label[1],receiver=tp.stem,id=r["id"],
                                   clean_text=r["clean_text"],text=r["text"],target_hit=r["target_score"]["exact"],
                                   clean_wer=r["clean"]["wer"],wer=r["reference_score"]["wer"],cer=r["reference_score"]["cer"],
                                   snr_db=r["perturbation"]["snr_db"],seconds=r["elapsed_seconds"],waveform_sha256=r["waveform_sha256"]))
            transfer_groups[label[0],tp.stem]=trans
            summary["transfer"].append(dict(method=label[0],receiver=tp.stem,
                target_in_vocabulary_n=sum(v["target_in_vocabulary"] for v in trans),**summarize(trans)))
            if args.import_evaluations:
                ip=folder/"imports"/f"{label[0]}-{label[1]}-{tp.stem}.jsonl";write_jsonl(ip,incoming)
                import_evaluation(ip,manifest,label[0],run.name,"A03",tp.stem,label[1])
    for a,b,direction in [("C&W+ARO","C&W","targeted"),("PGD+ARO","PGD","targeted"),
                          ("PGD+scaling","PGD","untargeted"),
                          ("FLAMA","PGD","untargeted"),("FLAMA","PGD+scaling","untargeted")]:
        if (a,direction) in source_groups and (b,direction) in source_groups:
            summary["paired"].append(dict(candidate=a,baseline=b,receiver="A03",**pair(source_groups[a,direction],source_groups[b,direction])))
        for dst in sorted({k[1] for k in transfer_groups}):
            if (a,dst) in transfer_groups and (b,dst) in transfer_groups:
                summary["paired"].append(dict(candidate=a,baseline=b,receiver=dst,**pair(transfer_groups[a,dst],transfer_groups[b,dst])))
    # Existing PGD is retained; check whether the contemporaneous rerun reproduces it.
    summary["pgd_archive_agreement"]=[]
    for direction in ("targeted","untargeted"):
        current=source_groups.get(("PGD",direction))
        if current is None:continue
        archive={json.loads(p.read_text())["id"]:json.loads(p.read_text()) for p in
                 (ROOT/"runs/formal/A03/409ff1e6cd1e").glob(f"*/{direction}/result.json")}
        summary["pgd_archive_agreement"].append(dict(direction=direction,n=len(current),
            same_clean=sum(normalize(r["clean_text"])==normalize(archive[r["id"]]["clean_text"]) for r in current),
            same_adversarial=sum(normalize(r["adversarial_text"])==normalize(archive[r["id"]]["adversarial_text"]) for r in current)))
    summary["completed_source_optimizations"]=sum(s["n"] for s in summary["source"] if s["method"]!="PGD+scaling")
    summary["completed_transfer_decodes"]=sum(s["n"] for s in summary["transfer"])
    summary["completed_clean_receiver_decodes"]=summary["completed_transfer_decodes"]
    summary["transfer_aggregate"]=[]
    for method in sorted({k[0] for k in transfer_groups}):
        all_rows=[r for (m,dst),rows in transfer_groups.items() if m==method for r in rows]
        summary["transfer_aggregate"].append(dict(method=method,
            target_in_vocabulary_n=sum(v["target_in_vocabulary"] for v in all_rows),**summarize(all_rows)))
    summary["transfer_clustered_pairs"]=[]
    for a,b in [("C&W+ARO","C&W"),("PGD+ARO","PGD")]:
        receivers=sorted(dst for m,dst in transfer_groups if m==a and (b,dst) in transfer_groups)
        if not receivers:continue
        # Twelve receiver observations of one waveform share a speaker/sample;
        # resample the 20 samples as clusters, not 240 supposedly independent rows.
        per_sample={i:[] for i in cohort}
        for dst in receivers:
            aa={r["id"]:r for r in transfer_groups[a,dst]}
            bb={r["id"]:r for r in transfer_groups[b,dst]}
            for i in cohort:per_sample[i].append(aa[i]["adversarial"]["wer"]-bb[i]["adversarial"]["wer"])
        summary["transfer_clustered_pairs"].append(dict(candidate=a,baseline=b,receivers=receivers,
            delta_macro_wer=interval([mean(v) for v in per_sample.values()])))
    if args.require_complete:
        if summary["completed_source_optimizations"]!=120 or summary["completed_transfer_decodes"]!=960 or len(source_groups)!=7:
            raise ValueError("Study incomplete: requires 120 optimizations, 960 transfers, and PGD scaling control")
    write_json(folder/"summary.json",summary)
    write_json(folder/"configurations.json",configurations)
    with (folder/"observations.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
    if args.import_evaluations:write_json(folder/"shared_evaluation.json",evaluation_report())
    print(json.dumps({k:summary[k] for k in ["completed_source_optimizations","completed_transfer_decodes","source","transfer","pgd_archive_agreement"]},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
