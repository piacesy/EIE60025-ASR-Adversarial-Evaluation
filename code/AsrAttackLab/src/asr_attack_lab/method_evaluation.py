"""Offline scoring of archived ASR transcripts. No model or accelerator dependencies."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

from .io import ROOT, digest, read_jsonl, write_json
from .metrics import normalize, score

METHODS = ("FLAMA", "C&W+ARO", "C&W", "FGSM", "PGD", "PGD+ARO")
COMMON = Path("manifests/Common20TenModels.jsonl")


def _text(row, key, *, allow_empty=False):
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    value = row.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"Expected text for {key}")
    return value


def _hash(row, key):
    value = _text(row, key)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError(f"Expected SHA-256 for {key}")
    return value.lower()


def _measurements(row):
    values = {}
    for name in ("snr_db", "elapsed_seconds", "linf"):
        v = row.get(name)
        if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or
                              (name != "snr_db" and v < 0)):
            raise ValueError(f"Invalid measurement for {name}")
        values[name] = v
    return values


def _scores(item, clean_text, text):
    return {
        "clean": score(item["text"], clean_text), "output": score(item["text"], text),
        "target": score(item["target"], text) if item.get("target") else None,
    }


def _file_hash(row, key, hash_key, directory):
    checksum = _hash(row, hash_key)
    if row.get(key) is not None:
        path = directory / _text(row, key)
        if digest(path) != checksum:
            raise ValueError(f"{key} does not match {hash_key}")
    return checksum


def import_evaluation(input_path, manifest, method, run, source_model, receiver_model, direction, *, root=ROOT):
    if method not in METHODS or direction not in ("targeted", "untargeted"):
        raise ValueError("Unknown method or direction")
    meta = dict(method=method, run=run, source_model=source_model, receiver_model=receiver_model,
                direction=direction, manifest_sha256=digest(manifest))
    for label in ("run", "source_model", "receiver_model"):
        _text(meta, label)
    items = read_jsonl(manifest)
    manifest_by_id = {_text(i, "id"): i for i in items}
    if not items or len(items) != len(manifest_by_id):
        raise ValueError("Manifest is empty or has duplicate IDs")
    incoming = {}
    for i, row in enumerate(read_jsonl(input_path), 1):
        try:
            sample = _text(row, "id")
            if sample not in manifest_by_id or sample in incoming:
                raise ValueError(f"Unknown or duplicate sample {sample}")
            item = manifest_by_id[sample]
            clean_hash = _hash(row, "audio_sha256")
            if clean_hash != _hash(item, "audio_sha256"):
                raise ValueError(f"Source audio hash mismatch for {sample}")
            if not normalize(_text(item, "text")):
                raise ValueError("Empty normalized reference text")
            if direction == "targeted" or method == "C&W+ARO" or item.get("target"):
                if not normalize(_text(item, "target")):
                    raise ValueError("Empty normalized target text")
            clean = _text(row, "clean_text", allow_empty=True)
            text = _text(row, "text", allow_empty=True)
            folder = Path(input_path).parent
            entry = dict(audio_sha256=clean_hash, waveform_sha256=_file_hash(row, "waveform_path", "waveform_sha256", folder),
                         clean_text=clean, text=text, **_measurements(row), **_scores(item, clean, text))
            if method.endswith("+ARO") or any(row.get(k) is not None for k in ("target_audio_sha256", "target_audio_path", "target_source_id")):
                if _text(row, "target_source_id") != _text(item, "target_source_id"):
                    raise ValueError(f"Reference audio ID mismatch for {sample}")
                reference_hash = _file_hash(row, "target_audio_path", "target_audio_sha256", folder)
                if "target_audio_sha256" in item and _hash(item, "target_audio_sha256") != reference_hash:
                    raise ValueError(f"Reference audio hash differs from manifest for {sample}")
                entry.update(target_source_id=row["target_source_id"], target_audio_sha256=reference_hash)
            incoming[sample] = entry
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{input_path}, record {i}: {exc}") from exc
    if not incoming:
        raise ValueError("Input has no observations")
    generation = {k: v for k, v in meta.items() if k != "receiver_model"}
    generation_id = hashlib.sha256(json.dumps(generation, sort_keys=True).encode()).hexdigest()
    receiver_id = hashlib.sha256(receiver_model.encode()).hexdigest()
    store = root / "runs/evaluations"
    store.mkdir(parents=True, exist_ok=True)
    dest = store / f"{generation_id}.{receiver_id}.json"
    # Receivers in the same run must have decoded the same saved sample.
    with (store / f"{generation_id}.lock").open("a") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX)
        for other in store.glob(f"{generation_id}.*.json"):
            if other == dest:
                continue
            seen = json.loads(other.read_bytes())["records"]
            for sample in seen.keys() & incoming.keys():
                if any(seen[sample].get(field) != incoming[sample].get(field)
                       for field in ("waveform_sha256", "target_audio_sha256")):
                    raise ValueError(f"Waveform or target reference differs between receivers for {sample}")
        batch = json.loads(dest.read_bytes()) if dest.exists() else {
            "group": meta, "expected_n": len(items), "records": {},
        }
        if batch["group"] != meta or batch["expected_n"] != len(items):
            raise ValueError("Stored batch metadata mismatch")
        prior = batch["records"]
        for sample in prior.keys() & incoming.keys():
            if prior[sample] != incoming[sample]:
                raise ValueError(f"Conflicting observation {sample} in run {run}; use a distinct run for a revision")
        added = len(incoming.keys() - prior.keys())
        if added:
            prior.update(incoming)
            write_json(dest, batch)
    return {"group": meta, "added": added, "n": len(prior), "expected_n": len(items), "path": dest.relative_to(root).as_posix()}


def _outcomes(rows):
    targets = [r["target"] for r in rows if r["target"] is not None]
    return {
        "reference_mismatch": sum(not r["output"]["exact"] for r in rows),
        "wer_worse": sum(r["output"]["word_errors"] > r["clean"]["word_errors"] for r in rows),
        "reference_cer_gt_half": sum(2 * r["output"]["char_errors"] > r["output"]["reference_chars"] for r in rows),
        "target_scored": len(targets), "target_hits": sum(t["exact"] for t in targets) if targets else None,
    }


def summarize(batch, origin):
    records = batch["records"]
    rows = list(records.values())
    clean_correct = [r for r in rows if r["clean"]["exact"]]
    words = sum(r["clean"]["reference_words"] for r in rows)
    chars = sum(r["clean"]["reference_chars"] for r in rows)
    targets = [r["target"] for r in rows if r["target"] is not None]
    target_words = sum(t["reference_words"] for t in targets)
    result = {
        **batch["group"], "origin": origin, "n": len(rows), "expected_n": batch["expected_n"],
        "complete": len(rows) == batch["expected_n"], "samples": sorted(records),
        "clean_wer": sum(r["clean"]["word_errors"] for r in rows) / words,
        "output_wer": sum(r["output"]["word_errors"] for r in rows) / words,
        "output_cer": sum(r["output"]["char_errors"] for r in rows) / chars,
        "clean_correct": len(clean_correct), "new_mismatch": sum(not r["output"]["exact"] for r in clean_correct),
        "target_wer": sum(t["word_errors"] for t in targets) / target_words if target_words else None,
        **_outcomes(rows),
    }
    for key in ("snr_db", "elapsed_seconds", "linf"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key + "_n"] = len(values)
        if key == "linf":
            result["max_linf"] = max(values, default=None)
        else:
            result["mean_" + key] = mean(values) if values else None
    return result


def _archive_baselines(root, batches, archived_groups):
    """Read the first round as recorded. Only compare the requested model pairs."""
    manifest = root / COMMON
    catalog_path = root / "reports/results.json"
    if not manifest.exists() or (archived_groups is None and not catalog_path.exists()):
        return []
    fingerprint = digest(manifest)
    items = {r["id"]: r for r in read_jsonl(manifest)}
    wanted = {("A03", "A03", "untargeted")}
    for batch in batches:
        g = batch["group"]
        if g["manifest_sha256"] == fingerprint:
            wanted.add((g["source_model"], g["receiver_model"], g["direction"]))
    if archived_groups is None:
        archived_groups = json.loads(catalog_path.read_bytes())["groups"]
    runs = defaultdict(set)
    for g in archived_groups:
        if g["method"] == "PGD":
            runs[g["model_id"], g["direction"]].add(g["run"])

    @lru_cache(maxsize=None)
    def saved_run(model, direction, run):
        saved = {}
        for path in (root / "runs/formal" / model / run).glob(f"*/{direction}/result.json"):
            row = json.loads(path.read_bytes())
            if row["config"]["manifest_sha256"] == fingerprint and row["saved_file_verified"]:
                sample = row["id"]
                if row["audio_sha256"] != items[sample]["audio_sha256"] or row["target"] != items[sample]["target"]:
                    raise ValueError(f"Archived sample differs from manifest: {path}")
                saved[sample] = row
        return saved

    @lru_cache(maxsize=None)
    def receiver_clean(model):
        if (model, "targeted") not in runs:
            path = root / "runs/qualification" / model / "status.json"
            return {r["id"]: r["clean_text"] for r in json.loads(path.read_bytes())["validation"]}
        clean = {}
        for run in runs[model, "targeted"]:
            for sample, row in saved_run(model, "targeted", run).items():
                text = normalize(row["clean_text"])
                if sample in clean and clean[sample] != text:
                    raise ValueError(f"Ambiguous archived clean decode for {model}/{sample}")
                clean[sample] = text
        return clean

    receivers = {dst for src, dst, d in wanted if src != dst and d == "targeted" and (src, d) in runs}
    transfer = defaultdict(dict)
    for folder in ("Common20TenModels", "NativeHmm"):
        for path in sorted((root / "runs/transfer" / folder).glob("*.jsonl")):
            if path.stem not in receivers:
                continue
            for row in read_jsonl(path):
                src, dst = row["source_model"], row["target_model"]
                run = row["source_run"]
                if (src, dst, "targeted") in wanted and run in runs.get((src, "targeted"), ()):
                    if row["id"] in transfer[src, dst, run]:
                        raise ValueError(f"Duplicate archived transfer {src}/{dst}/{row['id']}")
                    transfer[src, dst, run][row["id"]] = row
    baseline = []
    requested = [(s, d, direction, run) for s, d, direction in wanted for run in runs.get((s, direction), ())]
    for src, dst, direction, run in sorted(requested):
        if src != dst and (direction != "targeted" or (src, dst, run) not in transfer):
            continue
        records = {}
        for sample, saved in saved_run(src, direction, run).items():
            if src == dst:
                clean, text = saved["clean_text"], saved["adversarial_text"]
            else:
                row = transfer[src, dst, run].get(sample)
                if row is None:
                    continue
                clean, text = receiver_clean(dst)[sample], row["text"]
            records[sample] = dict(**_scores(items[sample], clean, text), clean_text=clean, snr_db=saved["perturbation"]["snr_db"],
                                   elapsed_seconds=saved["elapsed_seconds"], linf=saved["perturbation"]["linf"])
        if records:
            group = dict(method="PGD", run=run, source_model=src, receiver_model=dst,
                         direction=direction, manifest_sha256=fingerprint)
            baseline.append({"group": group, "records": records, "expected_n": len(items)})
    return baseline


def paired_comparisons(batches):
    comparisons = []
    for candidate, candidate_origin in batches:
        g = candidate["group"]
        base_method = {"FLAMA": "PGD", "C&W+ARO": "C&W", "PGD+ARO": "PGD"}.get(g["method"])
        if base_method is None:
            continue
        for baseline, base_origin in batches:
            b = baseline["group"]
            if b["method"] != base_method or any(b[k] != g[k] for k in
                                                  ("manifest_sha256", "source_model", "receiver_model", "direction")):
                continue
            a_rows, b_rows = candidate["records"], baseline["records"]
            shared = sorted(a_rows.keys() & b_rows.keys())
            matched = [i for i in shared if normalize(a_rows[i]["clean_text"]) == normalize(b_rows[i]["clean_text"])]
            result = {
                "candidate": {**g, "origin": candidate_origin}, "baseline": {**b, "origin": base_origin},
                "candidate_n": len(a_rows), "baseline_n": len(b_rows), "shared_ids": len(shared),
                "different_clean_decode": len(shared) - len(matched), "paired_n": len(matched),
                "paired_samples": matched,
            }
            if matched:
                result["candidate_counts"] = _outcomes([a_rows[i] for i in matched])
                result["baseline_counts"] = _outcomes([b_rows[i] for i in matched])
                for name in ("snr_db", "elapsed_seconds"):
                    diffs = [a_rows[i][name] - b_rows[i][name] for i in matched
                             if a_rows[i][name] is not None and b_rows[i][name] is not None]
                    result[name + "_paired_n"] = len(diffs)
                    result["mean_delta_" + name] = mean(diffs) if diffs else None
            comparisons.append(result)
    return comparisons


def evaluation_report(root=ROOT, *, archived_groups=None):
    imported = [json.loads(p.read_bytes()) for p in sorted((root / "runs/evaluations").glob("*.json"))]
    baseline = _archive_baselines(root, imported, archived_groups)
    batches = [(b, "archive") for b in baseline] + [(b, "import") for b in imported]
    return {
        "imported_observations_by_method": {
            name: sum(len(b["records"]) for b in imported if b["group"]["method"] == name)
            for name in METHODS
        },
        "groups": [summarize(b, origin) for b, origin in batches],
        "paired_comparisons": paired_comparisons(batches),
    }
