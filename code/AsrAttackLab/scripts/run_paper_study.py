"""Bounded local-device queues; child stdout/stderr remain in persistent logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from asr_attack_lab.io import ROOT, write_json
from asr_attack_lab.runner import spec_for


def worker(device,tasks,stage):
    completed=[]
    for name,env,args in tasks:
        log=ROOT/"logs/paper_study"/stage/f"{name}.log"
        log.parent.mkdir(parents=True,exist_ok=True)
        command=[str(ROOT.parent/"uvs"/env/".venv/bin/python"),str(ROOT/"scripts/run_paper_methods.py"),*args,"--device",device]
        print("START",name,device,log.relative_to(ROOT).as_posix(),flush=True)
        with log.open("a") as f:
            result=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        completed.append(dict(task=name,returncode=result.returncode,log=log.relative_to(ROOT).as_posix(),finished_at=time.time()))
        write_json(ROOT/"logs/paper_study"/stage/f"{device.replace(':','_')}.json",completed)
        print("DONE",name,result.returncode,flush=True)
        if result.returncode: raise RuntimeError(f"{name} failed; see {log}")
    return completed


def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=["generate","transfer"],required=True)
    p.add_argument("--stage",choices=["pilot","formal"],default="formal")
    p.add_argument("--devices",nargs="+",default=["cuda:0","cuda:1"])
    args=p.parse_args();tasks=[]
    if args.phase=="generate":
        for method,direction in [("FLAMA","untargeted"),("C&W+ARO","targeted"),("C&W","targeted"),
                                 ("PGD","untargeted"),("PGD","targeted"),("PGD+ARO","targeted")]:
            cmd=["generate","--method",method,"--direction",direction,"--stage",args.stage]
            if args.stage=="pilot": cmd += ["--manifest","manifests/smoke5.jsonl"]
            tasks.append((method+"-"+direction,"HfAsr",cmd))
    else:
        runs=[]
        for pth in sorted((ROOT/"runs/methods/formal").glob("*/*/run.json")):
            cfg=json.loads(pth.read_text())
            if cfg["direction"]=="targeted":
                completion=pth.parent/"completion.json"
                if not completion.exists() or json.loads(completion.read_text())["completed"]!=20:
                    raise RuntimeError(f"Incomplete source: {pth.parent}")
                runs.append(str(pth.parent))
        if len(runs)!=4: raise ValueError(f"Expected four targeted source runs, found {len(runs)}")
        for model in ["A04","A10","A05","A06","A07","A08","A09","B01","S01","S02","A01","A02"]:
            tasks.append((model,spec_for(model)["environment"],["transfer","--receiver",model,"--runs",*runs]))
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures=[pool.submit(worker,device,tasks[i::len(args.devices)],args.stage+"-"+args.phase)
                 for i,device in enumerate(args.devices)]
        for future in futures: future.result()


if __name__=="__main__": main()
