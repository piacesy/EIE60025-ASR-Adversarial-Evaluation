import unittest
from collections import Counter

from scripts.audit_transcript_alignment import align, late_outcomes, summarize


class TranscriptAlignmentTest(unittest.TestCase):
    def setUp(self):
        self.curve = [{"step": k, "loss": 10 - k} for k in range(1, 5)]
        self.candidates = [
            {"step": -1, "text": "start"}, {"step": 0, "text": "a"},
            {"step": 2, "text": "A!"}, {"step": 4, "text": "A B"},
        ]

    def test_decode_matches_next_recorded_loss(self):
        decodes, points = align("A B", self.candidates, self.curve, 4, 2)
        self.assertEqual(points, [(0, 9, "A", 1), (2, 7, "A", 1)])
        self.assertEqual(decodes[4], ("A B", 0))
        self.assertTrue(all(late_outcomes(points).values()))

    def test_same_distance_can_hide_a_change_in_transcript(self):
        points = [(0, 5, "A", 1), (2, 6, "B", 1), (4, 3, "B", 1)]
        self.assertEqual(late_outcomes(points), {
            "late_loss_net_down": True, "late_loss_down_each": False,
            "late_same_text": False, "late_one_error_each": True,
        })

    def test_missing_decode_or_loss_breaks_pairing(self):
        with self.assertRaises(ValueError):
            align("A B", self.candidates[:-1], self.curve, 4, 2)
        with self.assertRaises(ValueError):
            align("A B", self.candidates, self.curve[1:], 4, 2)

    def test_cohorts_use_saved_decode_not_final_decode(self):
        row = dict(model_id="M", sample_id="s", speaker_id="p", saved_word_errors=1,
                   final_word_errors=2, aligned_points=2,
                   **late_outcomes([(0, 5, "A", 1), (2, 4, "A", 1)]))
        cohorts = summarize([row], Counter())["cohorts_by_saved_word_errors"]
        self.assertEqual(cohorts["one"]["final_one_error"], 0)
        self.assertEqual(cohorts["one"]["late_fixed_one_each_loss_drop"], 1)
        self.assertEqual(cohorts["two"]["runs"], 0)
