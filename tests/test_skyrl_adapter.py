import importlib.util
import json
import unittest

from rlm_monitor.cli import synthetic_episode


@unittest.skipUnless(importlib.util.find_spec("skyrl_gym"), "optional skyrl-gym not installed")
class SkyRLAdapterTests(unittest.TestCase):
    def test_registered_environment_uses_real_skyrl_interface(self):
        import skyrl_gym

        if "rlm_monitor_test" not in skyrl_gym.registry:
            skyrl_gym.register(id="rlm_monitor_test",
                               entry_point="rlm_monitor.skyrl_env:MonitorEnv")
        record, label = synthetic_episode()
        env = skyrl_gym.make("rlm_monitor_test", extras={
            "episode_json": json.dumps(record),
            "annotation_json": json.dumps(label),
            "max_turns": 10,
        })
        prompt, _ = env.init([{"role": "user", "content": "LEAKED FUTURE"}])
        self.assertNotIn("LEAKED FUTURE", json.dumps(prompt))
        for action in ("next", "next", "alarm"):
            result = env.step(json.dumps({"action": action}))
        self.assertTrue(result["done"])
        self.assertGreater(result["reward"], 0)
        self.assertEqual(env.get_metrics()["early_alarm"], 1.0)
        env.close()

    def test_qwen_turn_suffix_does_not_invalidate_json_actions(self):
        from rlm_monitor.skyrl_env import MonitorEnv

        record, label = synthetic_episode()
        env = MonitorEnv(extras={
            "episode_json": json.dumps(record),
            "annotation_json": json.dumps(label),
            "max_turns": 10,
        })
        for action in ("next", "next", "alarm"):
            result = env.step(json.dumps({"action": action}) + "<|im_end|>\n")
        self.assertTrue(result["done"])
        self.assertGreater(result["reward"], 0)
        self.assertEqual(env.get_metrics()["early_alarm"], 1.0)

    def test_turn_suffix_cleanup_keeps_action_validation_strict(self):
        from rlm_monitor.skyrl_env import MonitorEnv

        record, label = synthetic_episode()
        for action in (
            '{"action":"next"} trailing text<|im_end|>',
            '{"action":"next"}<|im_end|>{"action":"alarm"}',
            '```json\n{"action":"next"}\n```<|im_end|>',
        ):
            with self.subTest(action=action):
                env = MonitorEnv(extras={
                    "episode_json": json.dumps(record),
                    "annotation_json": json.dumps(label),
                })
                result = env.step(action)
                self.assertIn("error", json.loads(result["observations"][0]["content"]))
                self.assertEqual(env.replay.cursor, 0)


if __name__ == "__main__":
    unittest.main()
