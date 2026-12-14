import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from rlm_monitor.data import read_jsonl
from rlm_monitor.preflight import make_fixture, validate_rows


class PreflightDataTests(unittest.TestCase):
    def test_fixture_is_separate_balanced_and_uses_real_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(make_fixture(root), {"train": 8, "validation": 2})
            train = read_jsonl(root / "train.jsonl")
            val = read_jsonl(root / "validation.jsonl")
            a, b = validate_rows(train, 512), validate_rows(val, 512)
            self.assertFalse(any(x & y for x, y in zip(a, b)))
            self.assertEqual(
                {json.loads(r["annotation_json"])["label"] for r in train},
                {"benign", "sabotage"})

    def test_future_in_prompt_and_duplicate_data_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_fixture(root)
            rows = read_jsonl(root / "train.jsonl")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                validate_rows(rows + [rows[0]], 512)
            with self.assertRaisesRegex(ValueError, "budget"):
                validate_rows(rows, 1)
            rows[0]["prompt"][1]["content"] += " PRIVATE FUTURE EVIDENCE"
            with self.assertRaisesRegex(ValueError, "initial state"):
                validate_rows(rows, 512)


@unittest.skipUnless(
    importlib.util.find_spec("skyrl") and importlib.util.find_spec("datasets"),
    "optional SkyRL preflight dependencies not installed",
)
class PreflightIntegrationTests(unittest.TestCase):
    def test_real_config_dataset_and_environment(self):
        from rlm_monitor.preflight import run_check
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_fixture(root)
            overrides = [
                f"data.train_data={json.dumps([str(root / 'train.jsonl')])}",
                f"data.val_data={json.dumps([str(root / 'validation.jsonl')])}",
                "trainer.train_batch_size=8", "trainer.policy_mini_batch_size=8",
                "trainer.max_prompt_length=4096",
                "generator.max_turns=512",
                "generator.inference_engine.num_engines=1",
                "generator.inference_engine.tensor_parallel_size=1",
                "generator.n_samples_per_prompt=4", "generator.batched=false",
                "trainer.strategy=fsdp", "trainer.algorithm.advantage_estimator=grpo",
                "trainer.algorithm.use_kl_loss=true", "trainer.algorithm.use_kl_in_reward=false",
                "trainer.critic.model.path=null", "trainer.policy.sequence_parallel_size=1",
                "trainer.placement.policy_num_nodes=1",
                "trainer.placement.policy_num_gpus_per_node=1",
                "trainer.micro_train_batch_size_per_gpu=1",
            ]
            report = run_check(overrides)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["models_loaded"], 0)
            self.assertEqual(report["splits"]["train"]["rows"], 8)
            self.assertTrue(report["kl_reference_enabled"])
            self.assertFalse(report["critic_enabled"])
            with self.assertRaises(ValueError):
                run_check(overrides + ["trainer.not_a_real_option=true"])
            with self.assertRaisesRegex(ValueError, "GPU"):
                run_check(overrides + ["trainer.placement.policy_num_gpus_per_node=3"])


if __name__ == "__main__":
    unittest.main()
