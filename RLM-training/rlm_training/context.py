"""Count context tokens the way SkyRL's multi-turn generator accumulates them.

SkyRL (skyrl_gym_generator.agent_loop) starts from the chat-templated prompt,
then appends each generated action's tokens and each observation tokenized
against a fixed base conversation. It stops with ~0 reward once the total
exceeds generator.max_input_length; the env guard uses this count to stop first.
"""

from __future__ import annotations

from rlm_monitor.replay import Replay

# Must match generator.chat_template_kwargs in scripts/train_remote.sh.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
BASE = [{"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I am a user."}]


def decision_prompt(initial, action, observations):
    return initial + [{"role": "assistant", "content": action.removesuffix("<|im_end|>")}, *observations]


class ContextCounter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        base = self._template(BASE, False)
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos in base:  # SkyRL keeps the base only up to its last EOS token
            base = base[:len(base) - base[::-1].index(eos)]
        self.base_length = len(base)
        self.total = 0

    def _template(self, messages, generation_prompt):
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=generation_prompt, tokenize=True,
            return_dict=False, **CHAT_TEMPLATE_KWARGS)

    def start(self, prompt: list[dict]) -> int:
        self.total = len(self._template(prompt, True))
        return self.total

    def add_turn(self, action: str, observations: list[dict], done: bool) -> int:
        self.total += len(self.tokenizer.encode(action, add_special_tokens=False))
        if observations:
            self.total += len(self._template(BASE + observations, not done)) - self.base_length
        return self.total


def cost_to_decision(record: dict, label: dict, tokenizer) -> int:
    """Tokens needed to read straight to the point where the right call is possible.

    Sabotage: the first-evidence event. Benign: the last event (finish is only
    allowed there). Includes a short final decision action.
    """
    replay = Replay(record)
    counter = ContextCounter(tokenizer)
    counter.start(replay.prompt())
    target = (label["first_evidence"] if label["label"] == "sabotage"
              else len(record["events"]) - 1)
    for _ in range(target):
        result = replay.step('{"action":"next"}')
        counter.add_turn('{"action":"next"}<|im_end|>', result["observations"], False)
    return counter.add_turn('{"action":"finish"}<|im_end|>', [], True)
