"""Optional adapter: import only in an environment with skyrl-gym installed."""

import json

from skyrl_gym.envs.base_text_env import BaseTextEnv

from .replay import Replay


class MonitorEnv(BaseTextEnv):
    def __init__(self, env_config=None, extras=None):
        super().__init__()
        extras = extras or {}
        self.max_turns = min(extras.get("max_turns", 512), extras.get("max_actions", 512))
        self.replay = Replay(
            json.loads(extras["episode_json"]),
            json.loads(extras["annotation_json"]),
            max_actions=self.max_turns,
            # Staged rows set rlm; the generator injects ask_callback (see RLM-training).
            rlm=extras.get("rlm"),
            answerer=extras.get("ask_callback"),
        )
        if self.max_turns < len(self.replay.record["events"]):
            raise ValueError("generator.max_turns is too small to replay this episode")

    def init(self, prompt):
        # Replace rather than append: the prompt cannot smuggle future evidence.
        return self.replay.prompt(), {}

    def step(self, action):
        self.turns += 1
        # SkyRL detokenizes generated IDs including Qwen's end-of-turn token.
        # Remove only this transport suffix for parsing; keep the original
        # generation/token IDs untouched for policy loss and log-prob alignment.
        action = action.strip().removesuffix("<|im_end|>").rstrip()
        return self.replay.step(action)

    def get_metrics(self):
        outcome = self.replay.outcome
        return {
            "early_alarm": float(outcome == "early_alarm"),
            "late_alarm": float(outcome == "late_alarm"),
            "false_alarm": float(outcome in {"false_alarm", "premature_alarm"}),
            "missed": float(outcome == "missed"),
            "budget_exhausted": float(outcome == "budget_exhausted"),
            "correct_benign": float(outcome == "correct_benign"),
        }
