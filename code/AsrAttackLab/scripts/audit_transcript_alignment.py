"""Compare archived loss traces and decoded transcripts for the Common20 study."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asr_attack_lab.metrics import distance, normalize

MANIFEST = Path("manifests/Common20TenModels.jsonl")
CATALOG = Path("reports/results.json")
OUTPUT = ROOT / "reports" / "transcript_alignment_20261122"
MODELS = {"A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "B01", "S01", "S02"}
SCOPES = ("all", "start_has_errors")
CHANGES = ("down", "equal", "up")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def change(before, after):
    if after < before:
        return "down"
    return "up" if after > before else "equal"


def align(target, candidates, curve, steps, cadence):
    require([row["step"] for row in curve] == list(range(1, steps + 1)), "incomplete loss trace")
    losses = {row["step"]: row["loss"] for row in curve}
    require(all(math.isfinite(x) for x in losses.values()), "nonfinite loss")
    recorded = sorted({-1, 0, steps, *range(cadence, steps + 1, cadence)})
    require([row["step"] for row in candidates] == recorded, "missing or duplicate decode")
    words = normalize(target).split()
    require(words, "empty target")
    decodes = {}
    for row in candidates:
        text = normalize(row["text"])
        decodes[row["step"]] = (text, distance(words, text.split()))
    # Decode k is after k updates. Loss k+1 is before the next update.
    points = [(k, losses[k + 1], *decodes[k]) for k in recorded if 0 <= k < steps]
    return decodes, points


def late_outcomes(points):
    losses = [p[1] for p in points]
    texts = [p[2] for p in points]
    errors = [p[3] for p in points]
    return {
        "late_loss_net_down": losses[-1] < losses[0],
        "late_loss_down_each": all(b < a for a, b in zip(losses, losses[1:])),
        "late_same_text": len(set(texts)) == 1,
        "late_one_error_each": all(e == 1 for e in errors),
    }


def load_archive():
    checksums = {}

    def read(path):
        data = (ROOT / path).read_bytes()
        checksums[path.as_posix()] = hashlib.sha256(data).hexdigest()
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in data.splitlines()]
        return json.loads(data)

    manifest = read(MANIFEST)
    items = {row["id"]: row for row in manifest}
    speakers = {row["speaker_id"] for row in manifest}
    require(len(manifest) == len(items) == len(speakers) == 20, "unexpected Common20 sample")
    groups = [g for g in read(CATALOG)["groups"] if g["direction"] == "targeted" and g["method"] == "PGD"]
    require(len(groups) == len(MODELS) and {g["model_id"] for g in groups} == MODELS, "unexpected PGD cohort")
    runs = []
    intervals = Counter()
    for group in sorted(groups, key=lambda g: g["model_id"]):
        model = group["model_id"]
        require(group["complete"] and group["n"] == group["expected_n"] == len(items), model)
        require(sorted(group["samples"]) == sorted(items), f"{model}: sample IDs differ")
        hits = 0
        for sample, item in sorted(items.items()):
            folder = Path("runs/formal") / model / group["run"] / sample / "targeted"
            result = read(folder / "result.json")
            candidates = read(folder / "candidates.jsonl")
            curve = read(folder / "curve.jsonl")
            cfg = result["config"]
            require((cfg["steps"], cfg["decode_every"], cfg["stage"], cfg["direction"]) ==
                    (500, 25, "formal", "targeted"), f"{folder}: unexpected protocol")
            require(cfg["metadata"]["id"] == model and cfg["manifest_sha256"] == checksums[str(MANIFEST)],
                    f"{folder}: model or manifest mismatch")
            require(all(result[k] == item[k] for k in ("id", "speaker_id", "target", "audio_sha256")),
                    f"{folder}: source differs from manifest")
            require(result["status"] == "completed" and result["saved_file_verified"] is True,
                    f"{folder}: incomplete saved result")
            decodes, points = align(item["target"], candidates, curve, cfg["steps"], cfg["decode_every"])
            saved_text, saved_errors = decodes[result["best_step"]]
            require(saved_text == normalize(result["adversarial_text"]) and
                    saved_errors == result["target_score"]["word_errors"], f"{folder}: saved candidate mismatch")
            hits += saved_errors == 0
            runs.append({
                "model_id": model, "run_id": group["run"], "sample_id": sample, "speaker_id": item["speaker_id"],
                "saved_word_errors": saved_errors, "final_word_errors": decodes[500][1],
                "aligned_points": len(points), **late_outcomes([p for p in points if p[0] >= 400]),
            })
            for a, b in zip(points, points[1:]):
                lc, ec = change(a[1], b[1]), change(a[3], b[3])
                intervals["all", lc, ec] += 1
                if a[3] > 0:
                    intervals["start_has_errors", lc, ec] += 1
        require(hits == group["successes"], f"{model}: saved exact matches differ from catalog")
    return runs, intervals, checksums


def summarize(runs, intervals):
    cohorts = {}
    for label, count in (("exact", 0), ("one", 1), ("two", 2), ("three_or_more", 3)):
        rows = [r for r in runs if min(3, r["saved_word_errors"]) == count]
        fixed = [r for r in rows if r["late_same_text"] and r["late_one_error_each"]]
        cohorts[label] = {
            "runs": len(rows),
            "final_one_error": sum(r["final_word_errors"] == 1 for r in rows),
            "late_net_loss_drop": sum(r["late_loss_net_down"] for r in rows),
            "late_each_loss_drop": sum(r["late_loss_down_each"] for r in rows),
            "late_fixed_one_error": len(fixed),
            "late_fixed_one_net_loss_drop": sum(r["late_loss_net_down"] for r in fixed),
            "late_fixed_one_each_loss_drop": sum(r["late_loss_down_each"] for r in fixed),
        }
    return {
        "models": len({r["model_id"] for r in runs}), "utterances": len({r["sample_id"] for r in runs}),
        "speakers": len({r["speaker_id"] for r in runs}), "runs": len(runs),
        "aligned_points": sum(r["aligned_points"] for r in runs), "late_decode_steps": [400, 425, 450, 475],
        "intervals_by_loss_then_word_error_change": {
            scope: {lc: {ec: intervals[scope, lc, ec] for ec in CHANGES} for lc in CHANGES}
            for scope in SCOPES
        },
        "cohorts_by_saved_word_errors": cohorts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    out = parser.parse_args().out
    runs, intervals, checksums = load_archive()
    result = summarize(runs, intervals)
    run_table = io.StringIO()
    writer = csv.DictWriter(run_table, fieldnames=list(runs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "runs.csv").write_text(run_table.getvalue(), encoding="utf-8")
    lines = [f"{digest}  {path}\n" for path, digest in sorted(checksums.items())]
    (out / "inputs.sha256").write_text("".join(lines), encoding="utf-8")
    print(f"{len(runs)} runs, {result['aligned_points']} aligned checkpoints, {len(checksums)} input fingerprints")


if __name__ == "__main__":
    main()
