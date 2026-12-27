"""Compare archived receiver transcripts against assigned and length-matched targets."""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asr_attack_lab.metrics import distance, normalize


def read_json(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@lru_cache(maxsize=None)
def edits(a, b):
    return distance(a.split(), b.split())


def summarize(rows):
    diffs = [r["edits_before"] - r["edits_after"] for r in rows]
    return {
        "n": len(rows), "closer": sum(d > 0 for d in diffs),
        "equal": diffs.count(0), "farther": sum(d < 0 for d in diffs),
        "exact": sum(r["edits_after"] == 0 for r in rows),
        "mean_target_wer_clean": mean(r["edits_before"] / r["length"] for r in rows),
        "mean_target_wer_transferred": mean(r["edits_after"] / r["length"] for r in rows),
        "mean_target_wer_reduction": mean(d / r["length"] for d, r in zip(diffs, rows)),
    }


def main():
    manifest = read_lines(ROOT / "manifests/Common20TenModels.jsonl")
    targets = {r["id"]: normalize(r["target"]) for r in manifest}
    assert len(manifest) == len(targets) == len(set(targets.values())) == 20
    controls = {s: [text for other, text in targets.items() if other != s and
                    len(text.split()) == len(t.split())] for s, t in targets.items()}
    catalog = read_json(ROOT / "reports/results.json")
    groups = {g["model_id"]: g for g in catalog["groups"] if g["direction"] == "targeted" and g["method"] == "PGD"}
    clean = {}
    source_exact = {}
    eligible = {}
    for model, group in groups.items():
        for sample, target in targets.items():
            entry = read_json(ROOT / "runs/formal" / model / group["run"] / sample / "targeted/result.json")
            assert entry["saved_file_verified"] and normalize(entry["target"]) == target
            clean[model, sample] = normalize(entry["clean_text"])
            source_exact[model, sample] = entry["target_score"]["exact"]
    for model in ["A01", "A02"]:
        for row in read_json(ROOT / "runs/qualification" / model / "status.json")["validation"]:
            clean[model, row["id"]] = normalize(row["clean_text"])
            eligible[model, row["id"]] = not row["unknown_target_words"] and row["target_differs"]

    rows = {}
    for folder in ("Common20TenModels", "NativeHmm"):
        for path in sorted((ROOT / "runs/transfer" / folder).glob("*.jsonl")):
            for r in read_lines(path):
                src, dst, sample = r["source_model"], r["target_model"], r["id"]
                key = (src, dst, sample)
                assert key not in rows and src != dst and r["source_run"] == groups[src]["run"]
                t, before, after = targets[sample], clean[dst, sample], normalize(r["text"])
                n = len(t.split())
                e0, e1 = edits(t, before), edits(t, after)
                assert (n, e1) == (r["target_score"]["reference_words"], r["target_score"]["word_errors"])
                comparable = controls[sample]
                rows[key] = {
                    "edits_before": e0, "edits_after": e1, "length": n,
                    "control_reduction": mean((edits(c, before) - edits(c, after)) / n for c in comparable)
                    if comparable else None,
                    "eligible_source_hit": source_exact[src, sample] and eligible.get((dst, sample), True),
                }
    pair_counts = Counter((src, dst) for src, dst, _ in rows)
    assert pair_counts == {(r["source"], r["target"]): r["n"] for r in catalog["transfer"]}
    assert len(pair_counts) == 132 and all(n == 20 for n in pair_counts.values())
    matched = [r for r in rows.values() if r["control_reduction"] is not None]
    assigned = summarize(matched)["mean_target_wer_reduction"]
    alternate = mean(r["control_reduction"] for r in matched)
    by_sample = Counter()
    for (_, _, sample), row in rows.items():
        if row["control_reduction"] is not None:
            by_sample[sample] += (row["edits_before"] - row["edits_after"]) / row["length"] - row["control_reduction"]
    print(json.dumps({
        "all": summarize(list(rows.values())),
        "successful_source_and_eligible_receiver": summarize([r for r in rows.values() if r["eligible_source_hit"]]),
        "same_length_controls": {
            "n": len(matched), "utterances": sum(bool(c) for c in controls.values()),
            "assigned_mean_wer_reduction": assigned, "control_mean_wer_reduction": alternate,
            "assigned_minus_control_reduction": assigned - alternate,
            "utterances_with_positive_difference": sum(v > 1e-12 for v in by_sample.values()),
            "utterances_with_negative_difference": sum(v < -1e-12 for v in by_sample.values()),
            "utterances_with_tied_difference": sum(abs(v) <= 1e-12 for v in by_sample.values()),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
