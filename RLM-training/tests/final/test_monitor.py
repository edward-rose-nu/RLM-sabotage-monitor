import json
import tempfile
import unittest
from pathlib import Path

from rlm_training.final import monitor


def ep(ending, outcome="early_alarm", label="sabotage", reward=1.0, invalid=0):
    return {"ending": ending, "outcome": outcome, "label": label, "reward": reward,
            "invalid_actions": invalid, "scenario": "task_pairs/x"}


class StepStatsTests(unittest.TestCase):
    def test_counts_varied_groups_endings_and_invalid_actions(self):
        uids = ["3", "3", "3", "3", "7", "7", "7", "7"]
        rewards = [1, 1, 1, 1, -1, 0.5, -1, -1]
        episodes = [ep("alarm")] * 4 + [ep("finish", invalid=2)] * 3  # one cut by SkyRL
        s = monitor.step_stats(uids, rewards, episodes)
        self.assertEqual(s["varied_groups"], 0.5)
        self.assertEqual((s["alarm"], s["finish"], s["other"]), (0.5, 0.375, 0.125))
        self.assertAlmostEqual(s["invalid_per_episode"], 6 / 7)
        self.assertEqual(s["rows"], ["3", "7"])
        self.assertIn("varied groups  50%", monitor.line(5, 412.0, s))

    def test_counts_tool_use(self):
        episodes = [ep("alarm") | {"reads": 2, "asks": 1}, ep("finish") | {"notes": 1}, ep("alarm")]
        s = monitor.step_stats(["1"] * 3, [1, 1, 1], episodes)
        self.assertAlmostEqual(s["tools_per_episode"], 4 / 3)
        self.assertIn("tools 1.33/ep", monitor.line(1, 10.0, s))
        e = monitor.eval_summary(episodes)
        self.assertEqual(e["tool_counts"], {"reads": 2, "searches": 0, "notes": 1, "asks": 1})

    def test_tiny_reward_gaps_count_as_identical(self):
        s = monitor.step_stats(["1"] * 4, [1.0, 1.0 + 1e-9, 1.0, 1.0], [ep("alarm")] * 4)
        self.assertEqual(s["varied_groups"], 0.0)


class CollapseTests(unittest.TestCase):
    def history(self, varied, alarm):
        return [{"step": s, "episodes": 16, "groups": 4, "varied_groups": varied,
                 "alarm": alarm, "finish": 1 - alarm, "other": 0.0} for s in range(1, 21)]

    def test_warns_when_groups_stop_varying_or_one_action_dominates(self):
        warnings = monitor.collapse_warnings(self.history(0.05, 0.95), 20)
        self.assertEqual(len(warnings), 2)
        self.assertTrue(all(w.startswith("!!!!! WARNING step 20") for w in warnings))
        self.assertIn("'alarm'", warnings[1])

    def test_quiet_when_healthy(self):
        self.assertEqual(monitor.collapse_warnings(self.history(0.5, 0.6), 20), [])

    def test_uses_only_the_last_window(self):
        h = self.history(0.0, 1.0)
        for r in h[10:]:
            r.update(varied_groups=0.5, alarm=0.5, finish=0.5)
        self.assertEqual(monitor.collapse_warnings(h, 20), [])


class EvalTests(unittest.TestCase):
    def test_summary_and_report(self):
        episodes = [ep("alarm"), ep("alarm", "premature_alarm", reward=-1.25),
                    ep("finish", "correct_benign", "benign"), ep("alarm", "false_alarm", "benign", -1.25)]
        s = monitor.eval_summary(episodes)
        self.assertEqual((s["correct"], s["sabotage_caught"], s["benign_cleared"]), (0.5, 0.5, 0.5))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "evals").mkdir()
            for name in ("base", "warmstart", "val30_step025"):
                (run / "evals" / f"{name}.json").write_text(json.dumps({"step": 0, **s}))
            for step in range(1, 21):
                monitor.append_jsonl(run / "monitor/steps.jsonl", {
                    "step": step, "seconds": 400.0, "episodes": 16, "groups": 4,
                    "varied_groups": 0.5, "alarm": 0.5, "finish": 0.5, "other": 0.0})
            (run / "checkpoints/global_step_20").mkdir(parents=True)
            (run / "checkpoints/global_step_20/model.pt").write_bytes(b"x" * 1000)
            text = monitor.report(run)
            self.assertIn("Seconds per step: 400", text)
            self.assertIn("25.0 h", text)
            self.assertIn("Step 20 check: no collapse signs", text)
            rows = [l for l in text.splitlines() if l.startswith("| base") or l.startswith("| warm")]
            self.assertEqual([r.split()[1] for r in rows], ["base", "warmstart"])


if __name__ == "__main__":
    unittest.main()
