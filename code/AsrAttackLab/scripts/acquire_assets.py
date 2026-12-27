import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="*")
    args = p.parse_args()
    models = json.loads((ROOT / "configs/models.json").read_text())
    with (ROOT.parent.parent / "data/models.csv").open(encoding="utf-8", newline="") as f:
        published = {r["id"]:r["model_revision"] for r in csv.DictReader(f)}
    failures = []
    for m in models:
        if m["id"] not in (args.ids or published):
            continue
        if not m.get("asset_format", "").startswith("hf"):
            continue
        dest = ROOT / "assets/models" / m["id"]
        try:
            pinned = {}
            report = ROOT / 'reports/assets.json'
            if report.exists():
                pinned = {r['id']: r.get('revision') for r in json.loads(report.read_text())}
            revision = published.get(m["id"]) or m.get('revision') or pinned.get(m['id'])
            existing = dest / 'asset_revision.json'
            if existing.exists() and revision and json.loads(existing.read_text()).get('revision') != revision:
                raise ValueError("Use a clean asset directory for the archived revision")
            info = HfApi(token=False).model_info(m["model"], revision=revision)
            files = [s.rfilename for s in info.siblings]
            patterns = ["*.json", "*.txt", "*.yaml", "*.yml", "*.model", "*.bpe", "*.safetensors", "*.nemo", "*.mvn", "*.npz", "*.pth", "*.pt"]
            if not any(f.endswith(".safetensors") for f in files):
                patterns.append("*.bin")
            if m["id"]=="S02":
                patterns=["exp/pretrained.pt","exp/epoch-30.pt","exp/jit_script_chunk_16_left_128.pt",
                          "data/lang_bpe_500/bpe.model","data/lang_bpe_500/tokens.txt"]
            if m['id']=='B01': patterns=['README.md','pytorch/whisper_mamba_final.pt']
            snapshot_download(m["model"], revision=info.sha, local_dir=dest,
                              allow_patterns=patterns, token=False, max_workers=4)
            (dest / "asset_revision.json").write_text(json.dumps({"model":m["model"], "revision":info.sha}))
            print(m["id"], "downloaded", info.sha, flush=True)
        except Exception as e:
            failures.append(m['id'])
            print(m["id"], type(e).__name__, str(e), flush=True)
    if not args.ids or 'B01' in args.ids:
        teacher=json.loads((ROOT.parent.parent/'data/assets.json').read_text())['teacher']
        dest=ROOT/'assets/models/B01/teacher'
        snapshot_download(teacher['model'], revision=teacher['revision'], local_dir=dest,
                          allow_patterns=['*.json','*.txt','model.safetensors'], token=False)
        (dest/'asset_revision.json').write_text(json.dumps(teacher))
    if not args.ids:
        assets=json.loads((ROOT.parent.parent/'data/assets.json').read_text())['representations']
        for name, asset in assets.items():
            dest=ROOT/'assets/representations'/name
            snapshot_download(asset['repo_id'], revision=asset['revision'], local_dir=dest,
                              allow_patterns=list(asset['files']),token=False)
    if failures:
        raise SystemExit("Failed downloads: " + ", ".join(failures))
