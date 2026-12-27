"""Apply FLAMA's same 12-step feasible scaling to the completed PGD control."""
import argparse
import json
import time
from pathlib import Path

import torch

from asr_attack_lab.adapters import load_adapter
from asr_attack_lab.audio import load_audio, pcm_project, perturbation, save_audio
from asr_attack_lab.io import ROOT, digest, write_json, write_jsonl
from asr_attack_lab.metrics import score
from asr_attack_lab.runner import runtime, spec_for


def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--device",default="cuda:0")
    args=p.parse_args();source=Path(args.run).resolve();config=json.loads((source/"run.json").read_text())
    if config["method"]!="PGD" or config["direction"]!="untargeted": raise ValueError("Requires untargeted PGD")
    torch.cuda.set_device(torch.device(args.device))
    adapter=load_adapter(spec_for("A03"),args.device)
    out=ROOT/"runs/methods/postprocessing"/source.name
    write_json(out/"run.json",{**config,"method":"PGD+scaling","source_run":str(source),
                               "scale_steps":12,"runtime":runtime(),"script_sha256":digest(__file__)})
    paths=sorted(source.glob("*/untargeted/result.json"))
    if len(paths)!=20: raise ValueError("Requires all Common20 results")
    for pth in paths:
        r=json.loads(pth.read_text());dest=out/r["id"]/"untargeted"
        if (dest/"result.json").exists():continue
        clean=load_audio(r["source_audio"],args.device)
        adv=load_audio(pth.parent/"adversarial.wav",args.device)
        if digest(pth.parent/"adversarial.wav")!=r["waveform_sha256"]: raise ValueError("Changed input")
        started=time.monotonic();best=adv;low,high=0.,1.;calls=0;candidates=[]
        if r["untargeted_success"]:
            for step in range(12):
                mid=(low+high)/2
                q=pcm_project(clean+mid*(adv-clean),clean,r["epsilon"])
                text=adapter.decode(q);calls+=1
                success=score(r["reference"],text)["wer"]>r["clean"]["wer"]
                candidates.append(dict(step=step,gamma=mid,success=success,text=text))
                if success: high=mid;best=q
                else: low=mid
        saved=save_audio(dest/"adversarial.wav",best,clean,r["epsilon"])
        text=adapter.decode(saved);calls+=1
        updated={**r,"adversarial_text":text,"adversarial":score(r["reference"],text),
                 "target_score":score(r["target"],text),"perturbation":perturbation(clean,saved),
                 "untargeted_success":score(r["reference"],text)["wer"]>r["clean"]["wer"],
                 "config":{**r["config"],"method":"PGD+scaling","source_run":str(source),"scale_steps":12},
                 "postprocessing_seconds":time.monotonic()-started,
                 "elapsed_seconds":r["elapsed_seconds"]+time.monotonic()-started,
                 "decode_calls":r["decode_calls"]+calls,
                 "model_forward_calls":r["model_forward_calls"]+calls,
                 "waveform_sha256":digest(dest/"adversarial.wav"),"saved_file_verified":True}
        if r["untargeted_success"] and not updated["untargeted_success"]: raise ValueError("Lost attack success")
        write_jsonl(dest/"scaling.jsonl",candidates);write_json(dest/"result.json",updated)
        print(r["id"],updated["perturbation"]["snr_db"],flush=True)
    write_json(out/"completion.json",dict(completed=20,finished_at=time.time()))


if __name__=="__main__":main()
