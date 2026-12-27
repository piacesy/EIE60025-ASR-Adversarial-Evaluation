"""Generate paper-method waveforms, or decode them with an existing receiver."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from asr_attack_lab.adapters import load_adapter
from asr_attack_lab.audio import load_audio
from asr_attack_lab.io import ROOT, digest, read_jsonl, write_json, write_jsonl
from asr_attack_lab.metrics import normalize, score
from asr_attack_lab.paper_attacks import run_attack
from asr_attack_lab.runner import runtime, spec_for

DEFAULTS = dict(steps=500, epsilon_db=-35, alpha_divisor=10, seed=20261116,
                decode_every=25, aro_beta=180., aro_layer=1, aro_pooling="temporal_mean",
                aro_extractor="A03 fine-tuned Wav2Vec2 hidden_states[1]",
                c_trials=5, initial_c=1., cw_lr=.001, flama_lr=.01,
                topk=5, softmin_beta=10., gate_kappa=1., warmup=20, gate_floor=.05,
                stabilization_steps=100, stabilization_lr=.001, tv_weight=.1,
                margin_tau=.1, scale_steps=12, confidence="frozen_clean_path")


def receiver(model, device):
    if model in ("A01","A02"):
        sys.path.insert(0,str(ROOT/"extensions"))
        from native_hmm import NativeHmm
        return NativeHmm(model)
    if model=="B01":
        sys.path.insert(0,str(ROOT/"extensions"))
        from hedgemamba_adapter import HedgeMambaAdapter
        return HedgeMambaAdapter(spec_for(model),device)
    return load_adapter(spec_for(model),device)


def generate(args):
    manifest=Path(args.manifest).resolve()
    rows=read_jsonl(manifest)[:args.limit]
    if args.stage=="formal":
        seal=json.loads(Path(str(manifest)+".seal.json").read_text())
        if seal["manifest_sha256"]!=digest(manifest) or "A03" not in seal["models"]:
            raise ValueError("Invalid common-manifest seal")
        if len(rows)!=20:
            raise ValueError("The formal Common20 study requires all 20 rows")
    target_refs={}
    if args.method.endswith("+ARO"):
        index=Path(args.target_index).resolve()
        wanted={r["target_source_id"] for r in rows}
        for r in read_jsonl(index):
            if r["id"] in wanted:
                target_refs[r["id"]]={**r,"audio":str((index.parent/r["audio"]).resolve())}
        for r in rows:
            ref=target_refs[r["target_source_id"]]
            if normalize(ref["text"])!=normalize(r["target"]):
                raise ValueError("Target audio transcript mismatch")
            ref["audio_sha256"]=digest(ref["audio"])
    device=torch.device(args.device)
    if device.type=="cuda": torch.cuda.set_device(device)
    base=load_adapter(spec_for("A03"),str(device))
    rt=runtime()
    cfg={**DEFAULTS,"steps":args.steps,"stage":args.stage,"method":args.method,
         "source_model":"A03","direction":args.direction or ("untargeted" if args.method=="FLAMA" else "targeted"),
         "manifest_sha256":digest(manifest),"metadata":base.metadata(),
         "code_sha256":rt["source_sha256"],"runner_sha256":digest(__file__),
         "target_references":target_refs}
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    out=ROOT/"runs/methods"/args.stage/args.method/signature
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"run.json",{**cfg,"runtime":rt,"manifest":manifest.name,"output":out.relative_to(ROOT).as_posix()})
    print("OUTPUT",out,flush=True)
    for i,row in enumerate(rows):
        dest=out/row["id"]/cfg["direction"]
        if (dest/"result.json").exists(): continue
        if digest(row["audio"])!=row["audio_sha256"]:
            raise ValueError("Changed source waveform")
        clean=load_audio(row["audio"],str(device))
        target_audio=None
        if target_refs:
            target_audio=load_audio(target_refs[row["target_source_id"]]["audio"],str(device))
        result=run_attack(base,clean,row,{**cfg,"seed":DEFAULTS["seed"]+i},dest,target_audio)
        print(json.dumps({"index":i+1,"n":len(rows),"method":args.method,"id":row["id"],
                          "target_hit":result["target_score"]["exact"],
                          "untargeted":result["untargeted_success"],"wer":result["adversarial"]["wer"],
                          "snr":result["perturbation"]["snr_db"],"seconds":result["elapsed_seconds"]}),flush=True)
    write_json(out/"completion.json",{"completed":len(rows),"finished_at":time.time()})


def transfer(args):
    device="cpu" if args.receiver in ("A01","A02") else args.device
    if device.startswith("cuda"): torch.cuda.set_device(torch.device(device))
    adapter=receiver(args.receiver,device)
    rt=runtime()
    if args.receiver in ("A01","A02","B01"):
        name="hedgemamba_adapter.py" if args.receiver=="B01" else "native_hmm.py"
        rt["extension_sha256"]=digest(ROOT/"extensions"/name)
    for run in args.runs:
        run=Path(run).resolve()
        config=json.loads((run/"run.json").read_text())
        rows=read_jsonl(config["manifest"])
        output=run/"transfer"/f"{args.receiver}.jsonl"
        results=read_jsonl(output) if output.exists() else []
        done={r["id"] for r in results}
        for row in rows:
            if row["id"] in done: continue
            paths=list((run/row["id"]).glob("*/result.json"))
            if len(paths)!=1: raise ValueError(f"Expected one generated example for {row['id']}")
            p=paths[0]; source=json.loads(p.read_text()); wav=p.parent/"adversarial.wav"
            if digest(wav)!=source["waveform_sha256"]: raise ValueError("Changed adversarial waveform")
            started=time.monotonic()
            clean_text=adapter.decode(load_audio(row["audio"],device))
            text=adapter.decode(load_audio(wav,device))
            results.append({"id":row["id"],"source_model":"A03","source_run":run.name,
                            "method":config["method"],"target_model":args.receiver,
                            "manifest_sha256":config["manifest_sha256"],"audio_sha256":row["audio_sha256"],
                            "waveform":str(wav),"waveform_sha256":digest(wav),
                            "clean_text":clean_text,"text":text,"clean":score(row["text"],clean_text),
                            "reference_score":score(row["text"],text),"target_score":score(row["target"],text),
                            "perturbation":source["perturbation"],"target_metadata":adapter.metadata(),
                            "elapsed_seconds":time.monotonic()-started,"runtime":rt})
            write_jsonl(output,results)
            print(args.receiver,config["method"],len(results),text,flush=True)


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate")
    g.add_argument("--method",choices=["FLAMA","C&W","C&W+ARO","PGD","PGD+ARO"],required=True)
    g.add_argument("--manifest",default="manifests/Common20TenModels.jsonl")
    g.add_argument("--target-index",default=str(ROOT / "datasets/librispeech_clean100/train.jsonl"))
    g.add_argument("--device",default="cuda:0"); g.add_argument("--limit",type=int)
    g.add_argument("--stage",choices=["pilot","formal"],default="formal")
    g.add_argument("--steps",type=int,default=500)
    g.add_argument("--direction",choices=["targeted","untargeted"])
    t=sub.add_parser("transfer"); t.add_argument("--receiver",required=True)
    t.add_argument("--device",default="cuda:0"); t.add_argument("--runs",nargs="+",required=True)
    args=p.parse_args()
    from asr_attack_lab.seeding import seed_everything
    seed_everything(DEFAULTS["seed"])
    if args.command=="generate": generate(args)
    else: transfer(args)


if __name__=="__main__": main()
