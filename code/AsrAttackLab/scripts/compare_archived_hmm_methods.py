"""Paired read-only comparison of direct RandomBlock and transferred PGD on HMMs."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asr_attack_lab.metrics import score


def read(path):
    return json.loads(path.read_bytes())


def analyze():
    groups = [g for g in read(ROOT / "reports/results.json")["groups"] if g["direction"] == "targeted"]
    pgd = {g["model_id"]: g["run"] for g in groups if g["method"] == "PGD" and g["complete"]}
    assert len(pgd) == 11
    paired = []
    for g in groups:
        if g["method"] != "RandomBlock":
            continue
        receiver = g["model_id"]
        assert g["complete"]
        records = defaultdict(dict)
        for line in (ROOT / "runs/transfer/NativeHmm" / f"{receiver}.jsonl").read_bytes().splitlines():
            t = json.loads(line)
            source = t["source_model"]
            assert t["source_run"] == pgd[source] and t["target_model"] == receiver
            assert source not in records[t["id"]]
            records[t["id"]][source] = t
        validation = read(ROOT / "runs/qualification" / receiver / "status.json")["validation"]
        eligible = {s["id"] for s in validation if s["target_differs"] and not s["unknown_target_words"]}
        assert eligible == set(g["samples"]) and len(eligible) == g["n"]
        for sample in sorted(eligible):
            q = read(ROOT / "runs/query/formal" / receiver / g["run"] / sample / "targeted/result.json")
            assert q["id"] == sample and q["saved_file_verified"] and q["config"]["queries"] == 500
            target = q["target"]
            direct = score(target, q["adversarial_text"])
            assert direct == q["target_score"] and records[sample].keys() == pgd.keys()
            transfer_scores = []
            for source, row in records[sample].items():
                source_path = ROOT / "runs/formal" / source / pgd[source] / sample / "targeted/result.json"
                original = read(source_path)
                assert original["audio_sha256"] == q["audio_sha256"] and original["target"] == target
                assert original["saved_file_verified"] and original["config"]["steps"] == 500
                assert math.isclose(q["epsilon"], original["epsilon"], rel_tol=1e-6)
                transferred = score(target, row["text"])
                assert transferred == row["target_score"]
                transfer_scores.append(transferred)
            paired.append({
                "receiver": receiver,
                "clean": score(target, q["clean_text"])["wer"],
                "direct": direct["wer"], "direct_exact": direct["exact"],
                "transfer": mean(t["wer"] for t in transfer_scores),
                "transfer_error_sum": sum(t["word_errors"] for t in transfer_scores),
                "direct_errors": direct["word_errors"], "sources": len(transfer_scores),
                "transfer_exact": sum(t["exact"] for t in transfer_scores),
            })
    return paired


def summary(rows):
    # Each receiver and eligible utterance contributes one observation in each arm.
    margins = [r["transfer_error_sum"] - r["sources"] * r["direct_errors"] for r in rows]
    return {
        "paired_cases": len(rows), "transfer_decodes": sum(r["sources"] for r in rows),
        "clean_target_wer_pct": 100 * mean(r["clean"] for r in rows),
        "direct_target_wer_pct": 100 * mean(r["direct"] for r in rows),
        "transferred_target_wer_pct": 100 * mean(r["transfer"] for r in rows),
        "direct_exact": sum(r["direct_exact"] for r in rows),
        "transfer_exact": sum(r["transfer_exact"] for r in rows),
        "direct_closer": sum(m > 0 for m in margins), "equal": margins.count(0),
        "transfer_closer": sum(m < 0 for m in margins),
    }


if __name__ == "__main__":
    rows = analyze()
    result = {m: summary([r for r in rows if r["receiver"] == m]) for m in sorted({r["receiver"] for r in rows})}
    result["all"] = summary(rows)
    print(json.dumps(result, indent=2))
