import csv
import importlib.util
from pathlib import Path
import tempfile
import time
import unittest

HAVE = importlib.util.find_spec("tensorboard") and importlib.util.find_spec("matplotlib")


def write_events(directory: Path, scalars: dict):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    writer = EventFileWriter(str(directory))
    for tag, points in scalars.items():
        for step, value in points:
            writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(
                value=[Summary.Value(tag=tag, simple_value=value)])))
    writer.close()


@unittest.skipUnless(HAVE, "needs tensorboard and matplotlib")
class PlotTests(unittest.TestCase):
    def test_plots_and_table_from_tensorboard_logs(self):
        from rlm_training.pilot.plots import load_scalars, make_plots
        with tempfile.TemporaryDirectory() as d:
            tb, out = Path(d) / "tb", Path(d) / "plots"
            steps = range(1, 7)
            write_events(tb, {
                "reward/avg_raw_reward": [(s, -1 + 0.1 * s) for s in steps],
                "eval/all/avg_score": [(0, -1.0), (3, -0.5), (6, 0.1)],
                "policy/policy_loss": [(s, 0.05 / s) for s in steps],
                "policy/policy_kl": [(s, 0.001 * s) for s in steps],
                "policy/grad_norm": [(s, 2.0) for s in steps],
                "environment/early_alarm": [(s, 0.1 * s) for s in steps],
                "environment/false_alarm": [(s, 0.5 - 0.05 * s) for s in steps],
                "environment/context_exhausted": [(s, 0.3) for s in steps],
                "environment/invalid_actions": [(s, 10.0 / s) for s in steps],
                "environment/reads": [(s, 1.0) for s in steps],
            })
            scalars = load_scalars(tb)
            self.assertEqual(scalars["eval/all/avg_score"], [(0, -1.0), (3, -0.5), (6, 0.1)])
            written = make_plots(scalars, out)
            for name in ("reward.png", "loss.png", "outcomes.png", "diagnostics.png",
                         "metrics.csv"):
                self.assertIn(out / name, written)
                self.assertGreater((out / name).stat().st_size, 0)
            with (out / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn({"step": "3", "metric": "eval/all/avg_score", "value": "-0.5"}, rows)

    def test_missing_metrics_are_skipped_not_fatal(self):
        from rlm_training.pilot.plots import make_plots
        with tempfile.TemporaryDirectory() as d:
            written = make_plots({"reward/avg_raw_reward": [(1, 0.0), (2, 0.5)]}, Path(d))
            self.assertIn(Path(d) / "reward.png", written)
            self.assertNotIn(Path(d) / "loss.png", written)


@unittest.skipUnless(HAVE, "needs tensorboard and matplotlib")
class ColabBackendTests(unittest.TestCase):
    def test_plots_ignore_inherited_notebook_backend(self):
        # Colab exports MPLBACKEND for its notebook; the plotting env has no such backend.
        import os, subprocess, sys
        env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline")
        code = "from rlm_training.pilot.plots import _style; _style()"
        result = subprocess.run([sys.executable, "-c", code], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
