import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from asr_attack_lab.io import digest, write_json, write_jsonl
from asr_attack_lab.method_evaluation import COMMON, evaluation_report, import_evaluation


class MethodEvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.jsonl"
        write_jsonl(self.manifest, [
            dict(id=k, text="AB", target="AX", audio_sha256="1"*64, target_source_id="ref-" + k)
            for k in ("one", "two", "three")
        ])

    def row(self, sample, **extra):
        return dict({"id": sample, "audio_sha256": "1"*64, "waveform_sha256": "2"*64,
                     "clean_text": "AB", "text": "AX"}, **extra)

    def ingest(self, method, rows, *, run="r1", source="source", receiver="source", filename="input.jsonl"):
        path = self.root / filename
        write_jsonl(path, rows)
        return import_evaluation(path, self.manifest, method, run, source, receiver, "untargeted", root=self.root)

    def test_flama_counts_and_matched_pgd(self):
        self.ingest("FLAMA", [self.row("one", clean_text="AY", snr_db=10),
                              self.row("two", text="", elapsed_seconds=2)])
        self.ingest("PGD", [self.row("one", clean_text="ay!", snr_db=6),
                            self.row("two", clean_text=""), self.row("three")])
        report = evaluation_report(self.root)
        flama = next(g for g in report["groups"] if g["method"] == "FLAMA")
        self.assertEqual((flama["reference_mismatch"], flama["wer_worse"], flama["target_hits"]), (2, 1, 1))
        self.assertEqual((flama["clean_correct"], flama["new_mismatch"], flama["reference_cer_gt_half"]), (1, 1, 1))
        self.assertFalse(flama["complete"])
        paired, = report["paired_comparisons"]
        self.assertEqual((paired["shared_ids"], paired["different_clean_decode"], paired["paired_n"]), (2, 1, 1))
        self.assertEqual(paired["mean_delta_snr_db"], 4)
        self.assertEqual(paired["elapsed_seconds_paired_n"], 0)
        self.assertIsNone(paired["mean_delta_elapsed_seconds"])

    def test_aro_runs_and_receivers_stay_separate(self):
        ref = self.root / "reference.asset"
        ref.write_bytes(b"reference fingerprint fixture")
        row = self.row("one", target_source_id="ref-one", target_audio_sha256=digest(ref),
                       target_audio_path=ref.name)
        for receiver in ("R1", "R2"):
            self.ingest("C&W+ARO", [row], receiver=receiver)
            self.ingest("C&W", [self.row("one")], receiver=receiver)
        self.ingest("C&W+ARO", [row], receiver="R1", run="r2")
        report = evaluation_report(self.root)
        self.assertEqual(len(report["groups"]), 5)
        self.assertEqual(len(report["paired_comparisons"]), 3)
        for comparison in report["paired_comparisons"]:
            self.assertEqual(comparison["candidate"]["receiver_model"], comparison["baseline"]["receiver_model"])
            self.assertEqual(comparison["paired_n"], 1)

    def test_retries_conflicts_and_all_or_nothing(self):
        row = self.row("one")
        self.assertEqual(self.ingest("FLAMA", [row])["added"], 1)
        self.assertEqual(self.ingest("FLAMA", [row])["added"], 0)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.ingest("FLAMA", [self.row("two"), self.row("one", text="changed")])
        for rows in ([self.row("two"), self.row("two")], [self.row("unknown")],
                     [self.row("two", audio_sha256="a"*64)], [self.row("two", elapsed_seconds=-1)]):
            with self.assertRaises(ValueError):
                self.ingest("FLAMA", rows)
        result, = evaluation_report(self.root)["groups"]
        self.assertEqual(result["samples"], ["one"])

    def test_untargeted_manifest_without_target_has_no_target_denominator(self):
        write_jsonl(self.manifest, [dict(id="one", text="AB", audio_sha256="1"*64)])
        self.ingest("FLAMA", [self.row("one")])
        group, = evaluation_report(self.root)["groups"]
        self.assertEqual(group["target_scored"], 0)
        self.assertIsNone(group["target_hits"])
        self.assertIsNone(group["target_wer"])

    def test_aro_requires_reference_identity_and_checks_supplied_files(self):
        for other in ({}, {"target_source_id": "other", "target_audio_sha256": "a"*64}):
            with self.assertRaises(ValueError):
                self.ingest("C&W+ARO", [self.row("one", **other)])
        path = self.root / "sample.asset"
        path.write_bytes(b"waveform fingerprint fixture")
        with self.assertRaisesRegex(ValueError, "waveform_path"):
            self.ingest("FLAMA", [self.row("one", waveform_path=path.name)])
        with self.assertRaisesRegex(ValueError, "target_audio_path"):
            self.ingest("C&W+ARO", [self.row("one", target_source_id="ref-one", target_audio_sha256="a"*64,
                                             target_audio_path=path.name)])
        self.assertEqual(evaluation_report(self.root)["groups"], [])

    def test_concurrent_partial_batches_merge(self):
        def add(sample):
            return self.ingest("FLAMA", [self.row(sample)], filename=sample + ".jsonl")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(add, ("one", "two", "three")))
        stored, = (self.root / "runs/evaluations").glob("*.json")
        self.assertEqual(set(json.loads(stored.read_bytes())["records"]), {"one", "two", "three"})
        result, = evaluation_report(self.root)["groups"]
        self.assertTrue(result["complete"])

    def test_different_receivers_must_reuse_the_same_waveform(self):
        self.ingest("FLAMA", [self.row("one")], receiver="R1")
        with self.assertRaisesRegex(ValueError, "between receivers"):
            self.ingest("FLAMA", [self.row("one", waveform_sha256="f"*64)], receiver="R2")
        self.ingest("FLAMA", [self.row("one", text="different decode")], receiver="R2")
        self.assertEqual(len(evaluation_report(self.root)["groups"]), 2)

    def test_pgd_runs_not_pooled_even_before_first_catalog_write(self):
        common = self.root / COMMON
        common.parent.mkdir()
        common.write_bytes(self.manifest.read_bytes())
        self.ingest("FLAMA", [self.row("one")], source="A03", receiver="A03")
        groups = []
        for run in ("first", "second"):
            path = self.root / "runs/formal/A03" / run / "one/untargeted/result.json"
            write_json(path, {
                "id": "one", "target": "AX", "clean_text": "AB", "adversarial_text": "AX",
                "config": {"manifest_sha256": digest(common)}, "audio_sha256": "1"*64,
                "saved_file_verified": True, "elapsed_seconds": 2, "perturbation": {"linf": 0.1, "snr_db": 20},
            })
            groups.append(dict(method="PGD", model_id="A03", direction="untargeted", run=run))
        report = evaluation_report(self.root, archived_groups=groups)
        self.assertEqual([(p["baseline"]["run"], p["paired_n"]) for p in report["paired_comparisons"]],
                         [("first", 1), ("second", 1)])
