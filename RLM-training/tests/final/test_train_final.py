"""train_final.sh flags, with a stub train_remote.sh that records its arguments."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "final" / "scripts" / "train_final.sh"


class TrainFinalTests(unittest.TestCase):
    def run_script(self, *args, **env):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "RLM-training/final/scripts").mkdir(parents=True)
        (tmp / "scripts").mkdir()
        shutil.copy(SCRIPT, tmp / "RLM-training/final/scripts/train_final.sh")
        (tmp / "scripts/train_remote.sh").write_text(
            'printf "%s\\n" "$@" > "$(dirname "$0")/../args.txt"\n'
            'echo "MODEL_PATH=$MODEL_PATH VAL_DATA=$VAL_DATA" >> "$(dirname "$0")/../args.txt"\n')
        full = dict(os.environ, MODEL_PATH="/m/warm", DATA="/d", RUN_DIR=str(tmp / "run"), **env)
        result = subprocess.run(["bash", str(tmp / "RLM-training/final/scripts/train_final.sh"), *args],
                                env=full, capture_output=True, text=True)
        args_file = tmp / "args.txt"
        return result, args_file.read_text().splitlines() if args_file.exists() else []

    def test_defaults(self):
        result, args = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("trainer.policy.model.lora.rank=32", "trainer.policy.model.lora.alpha=32",
                         "trainer.policy.optimizer_config.lr=1e-5", "trainer.epochs=1",
                         "generator.n_samples_per_prompt=4", "generator.max_input_length=16384",
                         "trainer.resume_mode=latest", "trainer.ckpt_interval=25",
                         "trainer.max_ckpts_to_keep=2", "trainer.eval_interval=25",
                         "trainer.eval_before_train=true", "trainer.micro_train_batch_size_per_gpu=1",
                         "trainer.micro_forward_batch_size_per_gpu=1", "--full-val", "/d/val100.jsonl"):
            self.assertIn(expected, args)
        self.assertIn("MODEL_PATH=/m/warm VAL_DATA=/d/val30.jsonl", args)
        self.assertFalse([a for a in args if a.startswith("trainer.max_training_steps")])
        self.assertFalse([a for a in args if "init_adapter_path" in a])

    def test_env_vars(self):
        _, args = self.run_script(LORA_RANK="64", LORA_ALPHA="128", LR="2e-5", MAX_STEPS="20",
                                  CKPT_INTERVAL="10", EVAL_BEFORE_TRAIN="false", MICRO_BATCH="4")
        for expected in ("trainer.policy.model.lora.rank=64", "trainer.policy.model.lora.alpha=128",
                         "trainer.micro_train_batch_size_per_gpu=4",
                         "trainer.micro_forward_batch_size_per_gpu=4",
                         "trainer.policy.optimizer_config.lr=2e-5", "trainer.max_training_steps=20",
                         "trainer.ckpt_interval=10", "trainer.eval_before_train=false"):
            self.assertIn(expected, args)

    def test_rank_must_be_one_vllm_accepts(self):
        result, args = self.run_script(LORA_RANK="24")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(args, [])

    def test_eval_only_uses_all_validation_rows_without_lora(self):
        _, args = self.run_script("--eval-only", "base")
        self.assertEqual(args[:2], ["--eval-only", "base"])
        self.assertIn("MODEL_PATH=/m/warm VAL_DATA=/d/val100.jsonl", args)
        # Last overrides win; no colocation, or vLLM's level-2 sleep discards the weights.
        self.assertEqual(args[-3:-1], ["trainer.policy.model.lora.rank=0",
                                       "trainer.placement.colocate_all=false"])

    def test_training_stays_colocated(self):
        _, args = self.run_script()
        self.assertNotIn("trainer.placement.colocate_all=false", args)


if __name__ == "__main__":
    unittest.main()
