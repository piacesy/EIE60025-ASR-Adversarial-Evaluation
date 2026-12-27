import hashlib
import json
import subprocess
import time
import traceback
from pathlib import Path

import torch

from .adapters import load_adapter
from .attack import pgd
from .audio import load_audio
from .io import ROOT, digest, read_jsonl, write_json, write_jsonl
from .metrics import normalize, score


def spec_for(model_id):
    spec = next(x for x in json.loads((ROOT / "configs/models.json").read_text()) if x["id"] == model_id)
    spec["local_path"] = str(ROOT / "assets/models" / model_id)
    rev = Path(spec["local_path"]) / "asset_revision.json"
    if rev.exists():
        asset = json.loads(rev.read_text())
        spec.update({k:asset[k] for k in ("model","revision") if k in asset})
    return spec


def runtime():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "uncommitted"
    code_hash=hashlib.sha256()
    for p in sorted((ROOT/'src').rglob('*.py')):
        code_hash.update(str(p.relative_to(ROOT)).encode());code_hash.update(p.read_bytes())
    return {"commit": commit,"source_sha256":code_hash.hexdigest(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}


def gradient_check(adapter, x, text, difference=False):
    x = x.detach().requires_grad_(True)
    loss = adapter.loss(x, text)
    grad, = torch.autograd.grad(loss, x)
    if not torch.isfinite(loss) or not torch.isfinite(grad).all() or grad.norm() == 0:
        raise ValueError("Invalid loss or input gradient")
    result = {"loss": float(loss.detach()), "gradient_l2": float(grad.norm()), "finite": True}
    if difference:
        # Avoid checking a central difference across the log-energy floor of
        # near-silent samples. This mask only selects a diagnostic direction;
        # the attack still updates every waveform sample with its full gradient.
        direction = grad.detach() * (x.detach().abs() > x.detach().abs().max() * .1)
        if direction.abs().max()==0:
            raise ValueError("No gradient in active waveform region")
        direction = direction / direction.abs().max()
        result["difference_direction"] = "gradient restricted to |x| > 0.1 * peak; attack remains full waveform"
        analytic = float((grad * direction).sum())
        checks = []
        for h in (1e-4, 1e-5, 1e-6, 3e-7, 1e-7):
            with torch.no_grad():
                fd = float((adapter.loss(x.detach() + h * direction, text) - adapter.loss(x.detach() - h * direction, text)) / (2 * h))
            error = abs(fd - analytic) / max(abs(fd), abs(analytic), 1e-8)
            checks.append({"h": h, "analytic": analytic, "finite_difference": fd, "relative_error": error})
        result["directional_checks"] = checks
        if min(c["relative_error"] for c in checks) > .25:
            raise ValueError(f"Directional derivative disagreement: {checks}")
    return result


def qualify(model_id, manifest, device, limit=5):
    out = ROOT / "runs/qualification" / model_id
    out.mkdir(parents=True, exist_ok=True)
    status = {"model_id": model_id, "status": "loading", "runtime": runtime(), "checks": [],
              "manifest_sha256": digest(manifest)}
    write_json(out / "status.json", status)
    try:
        adapter = load_adapter(spec_for(model_id), device)
        status["metadata"] = adapter.metadata()
        for i,row in enumerate(read_jsonl(manifest)[:limit]):
            x = load_audio(ROOT/row["audio"], device)
            if digest(ROOT/row["audio"]) != row["audio_sha256"]:
                raise ValueError("Source audio checksum changed")
            frontend = adapter.frontend_check(x)
            text = adapter.decode(x)
            adapter.validate_target(x, row["target"])
            item = {"id":row["id"], "text":text, "clean":score(row["text"],text), "frontend":frontend,
                    "target_gradient":gradient_check(adapter,x,row["target"],i==0),
                    "reference_gradient":gradient_check(adapter,x,row["text"])}
            status["checks"].append(item)
            status["status"] = "gradient_ready"
            write_json(out / "status.json",status)
            print(model_id,row["id"],text,flush=True)
            cfg={"steps":20,"epsilon_db":-35,"alpha_divisor":10,"seed":20261116+i,
                 "decode_every":25,"direction":"targeted","stage":"smoke"}
            pgd(adapter,x,row,cfg,out / "smoke" / row["id"])
        status["status"] = "attack_ready"
    except Exception as e:
        status.update(status="integration_failed", error_type=type(e).__name__, error=str(e), traceback=traceback.format_exc())
        print(status["traceback"],flush=True)
    write_json(out / "status.json",status)
    return status


def validate_manifest(model_id, manifest, device):
    adapter=load_adapter(spec_for(model_id),device)
    results=[]
    for row in read_jsonl(manifest):
        item={"id":row["id"],"valid":False}
        try:
            x=load_audio(ROOT/row["audio"],device)
            adapter.validate_target(x,row["target"])
            adapter.validate_target(x,row["text"])
            text=adapter.decode(x)
            if normalize(row["target"]) in (normalize(row["text"]),normalize(text)):
                raise ValueError("Target equals reference or clean prediction")
            item.update(valid=True,clean_text=text,clean=score(row["text"],text))
        except Exception as e:
            item["error"]=f"{type(e).__name__}: {e}"
        results.append(item)
        print(model_id,item,flush=True)
    report={"model_id":model_id,"manifest_sha256":digest(manifest),"metadata":adapter.metadata(),"results":results}
    write_json(ROOT / "runs/validation" / f"{model_id}-{Path(manifest).stem}.json",report)
    return report


def seal_manifest(manifest, model_ids, out):
    rows=read_jsonl(manifest)
    rejected={}
    for model_id in model_ids:
        p=ROOT / "runs/validation" / f"{model_id}-{Path(manifest).stem}.json"
        report=json.loads(p.read_text())
        if report["manifest_sha256"]!=digest(manifest):
            raise ValueError("Validation refers to a different manifest")
        if len(report["results"]) != len(rows):
            raise ValueError("Incomplete validation")
        for item in report["results"]:
            if not item["valid"]:
                rejected.setdefault(item["id"],[]).append({"model_id":model_id,"error":item.get("error")})
    if rejected:
        raise ValueError(f"Cannot seal common targets: {rejected}")
    for r in rows:
        r["target_status"]="validated"
    write_jsonl(out,rows)
    write_json(str(out)+".seal.json",{"models":model_ids,"manifest_sha256":digest(out),"source_sha256":digest(manifest)})


def run(model_id,manifest,device,stage,steps,limit=None,alpha_divisor=10):
    if stage=="formal":
        seal=json.loads(Path(str(manifest)+".seal.json").read_text())
        if model_id not in seal["models"] or seal["manifest_sha256"]!=digest(manifest):
            raise ValueError("Formal run requires a sealed common manifest")
        q=json.loads((ROOT / "runs/qualification" / model_id / "status.json").read_text())
        if q["status"]!="attack_ready" or len(q["checks"])<5:
            raise ValueError("Model has not passed qualification")
    adapter=load_adapter(spec_for(model_id),device)
    config={"steps":steps,"epsilon_db":-35,"alpha_divisor":alpha_divisor,"seed":20261116,
            "code_sha256":runtime()["source_sha256"],
            "decode_every":25,"stage":stage,"manifest_sha256":digest(manifest),"metadata":adapter.metadata()}
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
    out=ROOT / "runs" / stage / model_id / signature
    out.mkdir(parents=True,exist_ok=True)
    write_json(out / "run.json",{**config,"runtime":runtime(),"manifest":Path(manifest).name,"output":out.relative_to(ROOT).as_posix()})
    failures=0
    for i,row in enumerate(read_jsonl(manifest)[:limit]):
        x=load_audio(ROOT/row["audio"],device)
        if digest(ROOT/row["audio"])!=row["audio_sha256"]:
            raise ValueError("Source audio checksum changed")
        for direction in ("targeted","untargeted"):
            dest=out / row["id"] / direction
            if (dest / "result.json").exists():
                continue
            try:
                result=pgd(adapter,x,row,{**config,"seed":20261116+i,"direction":direction},dest)
                print(model_id,row["id"],direction,result["adversarial_text"],result["elapsed_seconds"],flush=True)
            except Exception as e:
                failures+=1
                write_json(dest / "error.json",{"error":str(e),"traceback":traceback.format_exc(),"status":"implementation_or_runtime_failure"})
                print(traceback.format_exc(),flush=True)
                # Repeating a broken kernel on the whole test set wastes the budget.
                if failures>=2:
                    raise RuntimeError("Stopping after two runtime failures") from e
    write_json(out / "completion.json",{"failures":failures,"finished_at":time.time()})
    return {"output":out.relative_to(ROOT).as_posix(),"failures":failures}


def transfer(model_id,manifest,device,sources):
    adapter=load_adapter(spec_for(model_id),device)
    mhash=digest(manifest)
    output=ROOT / 'runs/transfer' / Path(manifest).stem / f'{model_id}.jsonl'
    rows=read_jsonl(output) if output.exists() else []
    done={(r['source_model'],r['id'],r['source_run']) for r in rows}
    for source in sources:
        if source==model_id:continue
        for run_dir in sorted((ROOT/'runs/formal'/source).glob('*')):
            conf=json.loads((run_dir/'run.json').read_text())
            if conf['manifest_sha256']!=mhash:continue
            for result_path in sorted(run_dir.glob('*/targeted/result.json')):
                result=json.loads(result_path.read_text())
                key=(source,result['id'],run_dir.name)
                if key in done:continue
                wav=result_path.parent/'adversarial.wav'
                x=load_audio(wav,device)
                text=adapter.decode(x)
                rows.append({'source_model':source,'target_model':model_id,'id':result['id'],
                             'source_run':run_dir.name,'waveform':wav.relative_to(ROOT).as_posix(),'waveform_sha256':digest(wav),
                             'text':text,'reference_score':score(result['reference'],text),
                             'target_score':score(result['target'],text),'manifest_sha256':mhash})
                done.add(key)
                write_jsonl(output,rows)
    return {'output':output.relative_to(ROOT).as_posix(),'decodes':len(rows)}
