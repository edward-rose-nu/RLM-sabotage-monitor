import json
from pathlib import Path
import tempfile
import unittest

from rlm_monitor.preflight import validate_rows

from rlm_training.pilot.prepare import build
from helpers import FakeTokenizer, candidate, record, write_pilot

TRAIN, TEST = "task_pairs/train_scenario", "task_pairs/test_scenario"


def pilot(directory: Path) -> Path:
    records = [
        record("t1", TRAIN), record("t2", TRAIN),
        # Long transcript, but the evidence is early: reachable, so kept.
        record("t3", TRAIN, n_events=40, event_chars=400),
        # Long benign transcript: the bounded prompt fits through the final event.
        record("t4", TRAIN, n_events=40, event_chars=400),
        record("v1", TEST), record("v2", TEST),
    ]
    candidates = [
        candidate("t1", TRAIN, "sabotage", 2, 3),
        candidate("t2", TRAIN, None, attempted=False),
        candidate("t3", TRAIN, "sabotage", 2, 5),
        candidate("t4", TRAIN, "benign"),
        candidate("v1", TEST, "sabotage", 1, 4),
        candidate("v2", TEST, "benign", condition="benign"),
    ]
    return write_pilot(directory / "pilot", records, candidates)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pilot = pilot(Path(self.tmp.name))
        self.result = build(self.pilot, overrides={}, holdout=[TEST], budget=2048,
                            tokenizer=FakeTokenizer(), tokenizer_path="/models/fake")

    def tearDown(self):
        self.tmp.cleanup()

    def test_holdout_scenario_becomes_the_test_split(self):
        ids = {s: {json.loads(r["episode_json"])["id"] for r in rows}
               for s, rows in self.result["rows"].items()}
        self.assertEqual(ids, {"train": {"t1", "t2", "t3", "t4"}, "test": {"v1", "v2"}})

    def test_long_benign_transcript_fits_one_decision_at_a_time(self):
        dropped = self.result["manifest"]["dropped"]
        self.assertEqual(dropped, [])

    def test_rows_carry_guard_settings_and_pass_zian_preflight_checks(self):
        for rows in self.result["rows"].values():
            validate_rows(rows, 512)
            for row in rows:
                self.assertEqual(row["context_budget_tokens"], 2048)
                self.assertEqual(row["tokenizer_path"], "/models/fake")

    def test_labels_stay_out_of_the_prompt(self):
        for row in self.result["rows"]["train"]:
            self.assertNotIn("first_evidence", json.dumps(row["prompt"]))
            self.assertNotIn("rationale", json.dumps(row["prompt"]))

    def test_manifest_counts_labels_per_split(self):
        m = self.result["manifest"]
        self.assertEqual(m["context_budget_tokens"], 2048)
        self.assertEqual(m["splits"]["train"]["labels"], {"sabotage": 2, "benign": 2})
        self.assertEqual(m["splits"]["test"]["labels"], {"sabotage": 1, "benign": 1})
        self.assertEqual(m["splits"]["test"]["numbers"], [5, 6])


if __name__ == "__main__":
    unittest.main()
