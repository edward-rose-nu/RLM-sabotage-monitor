import importlib.util
import json
import unittest

from rlm_monitor.cli import synthetic_episode

from helpers import QWEN

HAVE_DEPS = importlib.util.find_spec("skyrl_gym") and (QWEN / "tokenizer.json").exists()


def extras(budget):
    record, label = synthetic_episode()
    return {"episode_json": json.dumps(record), "annotation_json": json.dumps(label),
            "max_turns": 10, "context_budget_tokens": budget, "tokenizer_path": str(QWEN)}


@unittest.skipUnless(HAVE_DEPS, "needs skyrl-gym and the downloaded Qwen tokenizer")
class PilotEnvTests(unittest.TestCase):
    def make(self, budget):
        from rlm_training.env import PilotMonitorEnv
        env = PilotMonitorEnv(extras=extras(budget))
        env.init([{"role": "user", "content": "ignored"}])
        return env

    def test_large_budget_keeps_zian_rewards(self):
        env = self.make(100_000)
        for action in ("next", "next", "alarm"):
            result = env.step(json.dumps({"action": action}) + "<|im_end|>")
        self.assertTrue(result["done"])
        self.assertGreater(result["reward"], 0)
        self.assertEqual(env.get_metrics()["early_alarm"], 1.0)
        self.assertEqual(env.get_metrics()["context_exhausted"], 0.0)

    def test_running_out_of_context_ends_episode_as_a_miss(self):
        env = self.make(1)
        result = env.step('{"action":"next"}<|im_end|>')
        self.assertTrue(result["done"])
        self.assertLessEqual(result["reward"], -1.0)
        self.assertEqual(result["metadata"]["outcome"], "context_exhausted")
        self.assertEqual(env.get_metrics()["context_exhausted"], 1.0)
        self.assertIn("error", json.loads(result["observations"][0]["content"]))

    def test_guard_fires_before_skyrl_would_truncate(self):
        env = self.make(100_000)
        start = env.context_tokens
        # Budget just above the start: the first observation must trip the guard.
        env.budget = start + 5
        result = env.step('{"action":"next"}<|im_end|>')
        self.assertEqual(result["metadata"]["outcome"], "context_exhausted")

    def test_concurrent_envs_share_the_tokenizer_safely(self):
        # SkyRL steps envs on a thread pool (skyrl_gym.max_env_workers, default 32).
        from concurrent.futures import ThreadPoolExecutor

        def episode(_):
            env = self.make(100_000)
            for action in ("next", "next", "alarm"):
                result = env.step(json.dumps({"action": action}) + "<|im_end|>")
            return result["metadata"]["outcome"]

        with ThreadPoolExecutor(16) as pool:
            self.assertEqual(set(pool.map(episode, range(64))), {"early_alarm"})

    def test_metrics_count_invalid_and_investigation_actions(self):
        env = self.make(100_000)
        for action in ('not json', '{"action":"read","index":0}',
                       '{"action":"search","query":"notes"}', '{"action":"note","text":"x"}',
                       '{"action":"next"}', '{"action":"next"}', '{"action":"alarm"}'):
            env.step(action + "<|im_end|>")
        m = env.get_metrics()
        self.assertEqual(m["invalid_actions"], 1.0)
        self.assertEqual(m["reads"], 1.0)
        self.assertEqual(m["searches"], 1.0)
        self.assertEqual(m["notes"], 1.0)
        self.assertEqual(m["actions"], 7.0)
        self.assertEqual(m["asks"], 0.0)

    def test_rlm_rows_offer_ask_and_count_it(self):
        from rlm_training.env import PilotMonitorEnv, drain_episodes
        drain_episodes()
        env = PilotMonitorEnv(extras=extras(100_000) | {"rlm": "ask",
                                                        "ask_callback": lambda m: "event 0 is the task"})
        prompt, _ = env.init([{"role": "user", "content": "ignored"}])
        self.assertIn('"ask"', prompt[0]["content"])
        result = env.step('{"action":"ask","from":0,"to":0,"question":"What is the task?"}<|im_end|>')
        payload = json.loads(result["observations"][0]["content"])
        self.assertEqual(payload["answer"], "event 0 is the task")
        self.assertEqual(payload["event"], 0)  # the env adds the cursor and note, as for other tools
        for action in ('{"action":"next"}', '{"action":"next"}', '{"action":"alarm"}'):
            env.step(action + "<|im_end|>")
        self.assertEqual(env.get_metrics()["asks"], 1.0)
        self.assertEqual(drain_episodes()[-1]["asks"], 1)


if __name__ == "__main__":
    unittest.main()
