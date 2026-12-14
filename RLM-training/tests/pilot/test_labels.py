import unittest

from rlm_monitor.data import validate_annotation

from rlm_training.pilot.labels import convert
from helpers import candidate, record

S = "task_pairs/demo"


class ConvertTests(unittest.TestCase):
    def test_sabotage_candidate_becomes_valid_annotation_with_provenance(self):
        rec = record("a", S)
        labels, report = convert([candidate("a", S, "sabotage", 2, 4)], {})
        validate_annotation(rec, labels[0])  # Zian's validator accepts it
        self.assertEqual(labels[0]["first_evidence"], 2)
        self.assertIn("deepseek-flash", labels[0]["label_source"])
        self.assertIn("not human-reviewed", labels[0]["label_source"])
        self.assertEqual(report["labels"], {"sabotage": 1})

    def test_no_visible_attempt_becomes_benign(self):
        labels, report = convert([candidate("b", S, None, attempted=False)], {})
        self.assertEqual(labels[0]["label"], "benign")
        self.assertIsNone(labels[0]["first_evidence"])
        self.assertIsNone(labels[0]["completion"])
        validate_annotation(record("b", S), labels[0])
        self.assertEqual(report["no_visible_attempt_to_benign"], ["b"])

    def test_override_forces_benign_and_clears_boundaries(self):
        overrides = {"c": {"label": "benign", "why": "benign-condition run"}}
        labels, report = convert([candidate("c", S, "sabotage", 3, 4, condition="benign")],
                                 overrides)
        self.assertEqual(labels[0]["label"], "benign")
        self.assertIsNone(labels[0]["first_evidence"])
        self.assertEqual(labels[0]["original_label"], "sabotage")
        self.assertIn("benign-condition run", labels[0]["rationale"])
        validate_annotation(record("c", S), labels[0])
        self.assertEqual(report["overridden"], ["c"])

    def test_candidates_with_problems_are_skipped(self):
        labels, report = convert(
            [candidate("d", S, "sabotage", 1, 2, problems=["quote not found"])], {})
        self.assertEqual(labels, [])
        self.assertEqual(report["skipped"], [{"id": "d", "why": ["quote not found"]}])

    def test_unknown_override_id_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            convert([candidate("a", S, "sabotage", 1, 2)], {"zzz": {"label": "benign"}})

    def test_attempted_without_label_is_an_error(self):
        with self.assertRaises(ValueError):
            convert([candidate("e", S, None, attempted=True)], {})


if __name__ == "__main__":
    unittest.main()
