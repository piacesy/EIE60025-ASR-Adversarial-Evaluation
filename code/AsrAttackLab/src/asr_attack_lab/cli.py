import argparse
import json
from pathlib import Path

from .io import ROOT
from .method_evaluation import COMMON, METHODS, evaluation_report, import_evaluation


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    d=sub.add_parser("prepare-data");d.add_argument("--out",default=str(ROOT / "manifests"))
    s=sub.add_parser("seal");s.add_argument("--manifest",required=True);s.add_argument("--models",nargs="+",required=True);s.add_argument("--out",required=True)
    e = sub.add_parser("import-evaluation", help="Score archived clean and evaluated transcripts")
    e.add_argument("--input", dest="input_path", type=Path, required=True, metavar="JSONL")
    e.add_argument("--manifest", type=Path, default=ROOT / COMMON)
    e.add_argument("--method", choices=METHODS, required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--source-model", required=True)
    e.add_argument("--receiver-model", required=True)
    e.add_argument("--direction", choices=("targeted", "untargeted"), required=True,
                   help="Objective used when creating the waveform, also for transfer evaluations")
    sub.add_parser("report-methods", help="Report method groups and paired comparisons as JSON")
    for name in ("qualify","validate","run","transfer"):
        c=sub.add_parser(name)
        c.add_argument("--model",required=True);c.add_argument("--manifest",required=True)
        c.add_argument("--device",default="cuda:0")
        if name in ("qualify","run"):
            c.add_argument("--limit",type=int,default=5 if name=="qualify" else None)
        if name=="run":
            c.add_argument("--stage",choices=["dev","formal"],required=True)
            c.add_argument("--steps",type=int,default=500)
            c.add_argument("--alpha-divisor",type=float,default=10)
        if name=="transfer":c.add_argument("--sources",nargs="+",required=True)
    args=p.parse_args();v=vars(args);cmd=v.pop("command")
    if cmd in ("prepare-data", "qualify", "validate", "run", "transfer"):
        from .seeding import seed_everything
        seed_everything(20261116)
    if cmd == "import-evaluation":
        try:
            result = import_evaluation(**v)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    elif cmd == "report-methods":
        result = evaluation_report()
    elif cmd=="prepare-data":
        from .data import prepare
        result=prepare(**v)
    else:
        from . import runner
        if "model" in v:v["model_id"]=v.pop("model")
        if "models" in v:v["model_ids"]=v.pop("models")
        fn={"qualify":runner.qualify,"validate":runner.validate_manifest,"seal":runner.seal_manifest,"run":runner.run,"transfer":runner.transfer}[cmd]
        result=fn(**v)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if isinstance(result,dict) and (result.get("status")=="integration_failed" or result.get("failures",0)>0):
        raise SystemExit(1)


if __name__=="__main__":
    main()
