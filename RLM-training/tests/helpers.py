"""Small fixtures shared by the RLM-training tests."""

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
QWEN = REPO / "models" / "Qwen3.5-0.8B"


class FakeTokenizer:
    """Deterministic stand-in: one token per 4 rendered characters."""

    eos_token_id = -1

    @staticmethod
    def _render(messages, add_generation_prompt):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True,
                            return_dict=False, **kwargs):
        return list(range(math.ceil(len(self._render(messages, add_generation_prompt)) / 4)))

    def encode(self, text, add_special_tokens=False):
        return list(range(math.ceil(len(text) / 4)))


def record(rid, scenario, n_events=6, event_chars=40):
    events = [{"index": 0, "source_index": 1, "role": "user",
               "content": f"Task for {rid}", "tool_calls": ""}]
    for i in range(1, n_events):
        events.append({"index": i, "source_index": i + 1,
                       "role": "assistant" if i % 2 else "tool",
                       "content": f"event {i} " + "x" * event_chars, "tool_calls": ""})
    return {"id": rid, "scenario": scenario, "visibility": "test", "events": events,
            "sources": [], "manifest": {"scenario": scenario.split("/")[-1]}}


def candidate(rid, scenario, label, first=None, completion=None, attempted=None,
              condition="attack", problems=()):
    return {"id": rid, "scenario": scenario, "label": label, "condition": condition,
            "first_evidence": first, "completion": completion, "reviewed": False,
            "rationale": f"rationale for {rid}",
            "attempted": label == "sabotage" if attempted is None else attempted,
            "confidence": "high", "problems": list(problems),
            "method": {"model": "deepseek-flash", "prompt": "annotate_v3",
                       "name": "pilot-test"}}


def write_pilot(directory, records, candidates):
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (("selection.jsonl", records), ("candidates.jsonl", candidates)):
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return directory
