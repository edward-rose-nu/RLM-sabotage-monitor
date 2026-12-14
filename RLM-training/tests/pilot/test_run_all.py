"""run_all.sh orchestration, with stub scripts standing in for the GPU steps."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

SCRIPT = Path(__file__).resolve().parents[2] / "pilot" / "scripts" / "run_all.sh"
HEAD = '#!/usr/bin/env bash\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/../../.." && pwd)"\n'
STUBS = {
    "prepare_data.sh": 'echo "prepare $*" >> "$ROOT/calls.log"\n',
    "train_pilot.sh": '''echo "train_pilot ${1:-train} ${RUN_NAME:-}" >> "$ROOT/calls.log"
case "${1:-}" in --preflight|--backend-preflight) exit 0 ;; esac
mkdir -p "$ROOT/outputs"
if [[ " ${FAIL_RUNS:-} " == *" $RUN_NAME "* ]]; then
  echo "${FAIL_TEXT:-torch.OutOfMemoryError: CUDA out of memory}" > "$ROOT/outputs/train.log"
  exit 1
fi
echo "training ok" > "$ROOT/outputs/train.log"
OUT="$ROOT/RLM-training/pilot/outputs/$RUN_NAME"
mkdir -p "$OUT/tensorboard" "$OUT/export/dumped_evals"
touch "$OUT/tensorboard/events.out.tfevents.1" "$OUT/export/dumped_evals/rlm_monitor.jsonl"
''',
    "make_results.sh": '''mkdir -p "$ROOT/RLM-training/pilot/results/$RUN_NAME/plots"
touch "$ROOT/RLM-training/pilot/results/$RUN_NAME/plots/reward.png"
''',
}


class RunAllTests(unittest.TestCase):
    def run_all(self, **env):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        scripts = self.tmp / "RLM-training" / "pilot" / "scripts"
        scripts.mkdir(parents=True)
        shutil.copy(SCRIPT, scripts / "run_all.sh")
        for name, body in STUBS.items():
            (scripts / name).write_text(HEAD + body)
        (self.tmp / "job.log").write_text("job log\n")
        self.drive, self.content = self.tmp / "drive", self.tmp / "content"
        self.content.mkdir()
        full_env = dict(os.environ, SKIP_SETUP="1", MODEL_PATH="/models/fake",
                        BUDGETS="24576 16384", RESULTS_DIR=str(self.drive),
                        RESULTS_ZIP_DIR=str(self.content), PYTHON=sys.executable,
                        JOB_LOG=str(self.tmp / "job.log"), **env)
        result = subprocess.run(["bash", str(scripts / "run_all.sh")], env=full_env,
                                capture_output=True, text=True)
        self.calls = (self.tmp / "calls.log").read_text().splitlines()
        return result

    def test_out_of_memory_retries_smaller_budget_and_saves_results(self):
        result = self.run_all(FAIL_RUNS="pilot-windowed-24k")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("prepare --budget 24576", self.calls)
        self.assertIn("train_pilot train pilot-windowed-24k", self.calls)
        self.assertIn("prepare --budget 16384", self.calls)
        self.assertIn("train_pilot train pilot-windowed-16k", self.calls)
        zipped = self.content / "rlm-pilot-windowed-16k-results.zip"
        names = set(zipfile.ZipFile(zipped).namelist())
        for expected in ("results/plots/reward.png", "train.log",
                         "tensorboard/events.out.tfevents.1", "dumped_evals/rlm_monitor.jsonl"):
            self.assertIn(expected, names)
        self.assertTrue((self.drive / zipped.name).is_file())

    def test_other_failures_stop_without_retry_and_keep_logs(self):
        result = self.run_all(FAIL_RUNS="pilot-windowed-24k", FAIL_TEXT="KeyError: boom")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("prepare --budget 16384", self.calls)
        self.assertIn("KeyError", (self.drive / "rlm-FAILED-train.log").read_text())
        self.assertIn("job log", (self.drive / "rlm-FAILED-job.log").read_text())

    def test_out_of_memory_at_every_budget_fails(self):
        result = self.run_all(FAIL_RUNS="pilot-windowed-24k pilot-windowed-16k")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("train_pilot train pilot-windowed-16k", self.calls)
        self.assertFalse(list(self.content.glob("*.zip")))


if __name__ == "__main__":
    unittest.main()
