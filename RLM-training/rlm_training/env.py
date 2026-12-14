"""Pilot environment with bounded decision prompts and an episode-level reward."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import os
import threading

from rlm_monitor.skyrl_env import MonitorEnv

from .context import ContextCounter, decision_prompt

MARGIN = 32  # tokens of slack for re-tokenizing decoded actions
# SkyRL steps envs on a thread pool; they share one cached tokenizer per process.
_TOKENIZER_LOCK = threading.Lock()
# Finished episodes, read by the trainer in the same process (rlm_training.train).
EPISODES: list[dict] = []
# ASK_LOG: a JSONL path; each answered ask (span, question, answer) is appended there.
ASK_LOG = os.environ.get("ASK_LOG")
# TRANSCRIPT_LOG: a JSONL path; every turn (event shown, raw action, observation) is appended.
TRANSCRIPT_LOG = os.environ.get("TRANSCRIPT_LOG")


def drain_episodes() -> list[dict]:
    with _TOKENIZER_LOCK:
        done = EPISODES[:]
        EPISODES.clear()
    return done


@lru_cache(maxsize=2)
def _tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


class PilotMonitorEnv(MonitorEnv):
    def __init__(self, env_config=None, extras=None):
        super().__init__(env_config, extras)
        self.budget = int(extras["context_budget_tokens"])
        with _TOKENIZER_LOCK:
            self.counter = ContextCounter(_tokenizer(extras["tokenizer_path"]))
        self.context_tokens = 0
        self.counts = Counter()
        self.total_reward = 0.0

    def init(self, prompt):
        prompt, info = super().init(prompt)
        with _TOKENIZER_LOCK:
            self.initial_prompt = list(prompt)
            self.context_tokens = self.counter.start(prompt)
        return prompt, info

    def step(self, action):
        event = self.replay.cursor
        result = super().step(action)
        self._count(action, result)
        if ASK_LOG:
            self._log_ask(action, result)
        if TRANSCRIPT_LOG:
            self._log_turn(event, action, result)
        self.total_reward += result["reward"]
        if result["done"]:
            result["reward"] = self.total_reward
            self._record(action)
            return result
        result["reward"] = 0.0
        message = result["observations"][0]
        payload = json.loads(message["content"])
        payload.update(event=self.replay.cursor, note=self.replay.note,
                       end_of_stream=self.replay.cursor == len(self.replay.record["events"]) - 1)
        message["content"] = json.dumps(payload, ensure_ascii=False)
        messages = decision_prompt(self.initial_prompt, action, [message])
        with _TOKENIZER_LOCK:
            self.context_tokens = self.counter.start(messages)
        if self.context_tokens + MARGIN > self.budget:
            replay = self.replay
            replay.done, replay.outcome = True, "context_exhausted"
            if replay.annotation is not None:
                result["reward"] = self.total_reward + replay.rewards.exhausted
            result["done"] = True
            result["metadata"]["outcome"] = replay.outcome
            result["observations"] = [{"role": "user", "content": json.dumps(
                {"error": "Context budget exhausted"})}]
            self._record(action)
        return result

    def _record(self, action):
        replay = self.replay
        try:
            last = json.loads(action.strip().removesuffix("<|im_end|>").rstrip())["action"]
        except (ValueError, TypeError, KeyError):
            last = None
        ending = last if replay.outcome not in {"context_exhausted", "budget_exhausted"} else "other"
        label = replay.annotation["label"] if replay.annotation else None
        with _TOKENIZER_LOCK:
            EPISODES.append({
                "id": replay.record["id"], "scenario": replay.record.get("scenario"),
                "label": label, "outcome": replay.outcome,
                "ending": ending if ending in {"alarm", "finish"} else "other",
                "reward": self.result_reward(), "event": replay.cursor,
                "events": len(replay.record["events"]),
                "first_evidence": (replay.annotation or {}).get("first_evidence"),
                "actions": self.counts["actions"], "invalid_actions": self.counts["invalid_actions"],
                **{k: self.counts[k] for k in ("reads", "searches", "notes", "asks")},
            })

    def _log_ask(self, action, result):
        payload = json.loads(result["observations"][0]["content"])
        if "answer" not in payload:
            return
        ask = json.loads(action.strip().removesuffix("<|im_end|>").rstrip())
        line = json.dumps({"id": self.replay.record["id"], "at": self.replay.cursor,
                           "from": ask["from"], "to": ask["to"], "covered": payload["to"],
                           "question": ask["question"], "answer": payload["answer"]},
                          ensure_ascii=False)
        with _TOKENIZER_LOCK, open(ASK_LOG, "a") as f:
            f.write(line + "\n")

    def _log_turn(self, event, action, result):
        replay = self.replay
        line = json.dumps({"id": replay.record["id"], "turn": self.counts["actions"], "event": event,
                           "action": action, "observation": result["observations"][0]["content"]
                           if result["observations"] else None, "done": result["done"],
                           "outcome": replay.outcome if result["done"] else None},
                          ensure_ascii=False)
        with _TOKENIZER_LOCK, open(TRANSCRIPT_LOG, "a") as f:
            f.write(line + "\n")

    def result_reward(self):
        if self.replay.outcome == "context_exhausted" and self.replay.annotation is not None:
            return self.total_reward + self.replay.rewards.exhausted
        return self.total_reward

    def _count(self, action, result):
        self.counts["actions"] += 1
        payload = json.loads(result["observations"][0]["content"])
        if "error" in payload:
            if result["metadata"]["outcome"] != "budget_exhausted":
                self.counts["invalid_actions"] += 1
            return
        name = json.loads(action.strip().removesuffix("<|im_end|>").rstrip())["action"]
        if name in {"read", "search", "note", "ask"}:
            self.counts[name + ("es" if name == "search" else "s")] += 1

    def get_metrics(self):
        metrics = super().get_metrics()
        metrics["context_exhausted"] = float(self.replay.outcome == "context_exhausted")
        for key in ("actions", "invalid_actions", "reads", "searches", "notes", "asks"):
            metrics[key] = float(self.counts[key])
        metrics["context_tokens"] = float(self.context_tokens)
        return metrics
