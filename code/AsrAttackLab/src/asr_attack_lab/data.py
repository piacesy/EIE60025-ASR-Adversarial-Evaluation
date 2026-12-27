import random
from pathlib import Path

from .io import digest, read_jsonl, write_json, write_jsonl
from .metrics import normalize

DATA = Path(__file__).resolve().parents[2] / "datasets"


def select(rows, count, seed):
    """Round-robin duration bins, preferring least-used speakers; nested prefixes."""
    rng = random.Random(seed)
    bins = [[] for _ in range(3)]
    for r in rows:
        if 2 <= r["duration"] <= 8:
            bins[min(2, int((r["duration"] - 2) / 2))].append(r)
    for b in bins:
        rng.shuffle(b)
    counts, out = {}, []
    while len(out) < count:
        b = bins[len(out) % 3]
        if not b:
            raise ValueError("Insufficient eligible examples in duration stratum")
        idx = min(range(len(b)), key=lambda i: counts.get(str(b[i]["speaker_id"]), 0))
        r = b.pop(idx)
        sid = str(r["speaker_id"])
        counts[sid] = counts.get(sid, 0) + 1
        out.append(dict(r))
    return out


def prepare(out, seed=20261116):
    out = Path(out)
    inputs = {"dev": DATA / "librispeech_clean100/eval.jsonl",
              "test": DATA / "librispeech_testclean/test.jsonl",
              "targets": DATA / "librispeech_clean100/train.jsonl"}
    pools = {k: read_jsonl(v) for k, v in inputs.items()}
    targets = [r for r in pools["targets"] if 4 <= len(normalize(r["text"]).split()) <= 8]
    random.Random(seed + 1).shuffle(targets)
    cursor = 0
    selections = {}
    for split, n in (("dev", 20), ("test", 100)):
        rows = select(pools[split], n, seed)
        for r in rows:
            p = Path(r["audio"])
            p = p if p.is_absolute() else inputs[split].parent / p
            r["audio"] = p.relative_to(DATA.parent).as_posix()
            r["audio_sha256"] = digest(p)
            while normalize(targets[cursor]["text"]) == normalize(r["text"]):
                cursor += 1
            t = targets[cursor]
            cursor += 1
            r.update(target=normalize(t["text"]), target_source_id=t["id"],
                     target_source_split="train.clean.100", split=split,
                     target_status="candidate_pending_model_validation")
        selections[split] = rows
    write_jsonl(out / "dev20.jsonl", selections["dev"])
    write_jsonl(out / "smoke5.jsonl", selections["dev"][:5])
    write_jsonl(out / "test100.candidates.jsonl", selections["test"])
    write_jsonl(out / "test20.candidates.jsonl", selections["test"][:20])
    write_json(out / "provenance.json", {
        "seed": seed, "dataset": "openslr/librispeech_asr", "revision": "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
        "license": "CC-BY-4.0", "source_manifests": {k: {"path": v.relative_to(DATA.parent).as_posix(), "sha256": digest(v), "rows": len(pools[k])} for k,v in inputs.items()},
        "selection": "2–8 s; round-robin [2,4), [4,6), [6,8]; least-used speaker first; seeded ties",
        "counts": {"smoke5": 5, "dev20": 20, "test20": 20, "test100": 100},
        "targets": "4–8 words from train-clean-100; formal use requires every participating model to validate"})
    return {"output": out.name, "test_speakers": len({r['speaker_id'] for r in selections['test']})}
