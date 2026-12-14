import json
import unittest

from rlm_monitor.replay import Replay

from rlm_training.context import ContextCounter, cost_to_decision
from helpers import QWEN, FakeTokenizer, candidate, record

S = "task_pairs/demo"


class FakeTokenizerCounterTests(unittest.TestCase):
    def test_initial_count_is_the_generation_prompt_length(self):
        replay = Replay(record("a", S))
        counter = ContextCounter(FakeTokenizer())
        tok = FakeTokenizer()
        self.assertEqual(counter.start(replay.prompt()),
                         len(tok.apply_chat_template(replay.prompt(), add_generation_prompt=True)))

    def test_each_step_adds_action_and_observation(self):
        replay = Replay(record("a", S))
        counter = ContextCounter(FakeTokenizer())
        before = counter.start(replay.prompt())
        result = replay.step('{"action":"next"}')
        after = counter.add_turn('{"action":"next"}', result["observations"], result["done"])
        self.assertGreater(after, before + len(result["observations"][0]["content"]) // 4)

    def test_cost_grows_with_distance_to_decision(self):
        rec = record("a", S, n_events=8)
        tok = FakeTokenizer()
        early = cost_to_decision(rec, candidate("a", S, "sabotage", 2, 3), tok)
        benign = cost_to_decision(rec, {"label": "benign"}, tok)
        self.assertLess(early, benign)


@unittest.skipUnless((QWEN / "tokenizer.json").exists(), "Qwen tokenizer not downloaded")
class QwenCounterTests(unittest.TestCase):
    def test_counter_tracks_full_chat_retokenization_closely(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
        rec = record("a", S, n_events=12, event_chars=900)
        replay = Replay(rec)
        counter = ContextCounter(tok)
        messages = replay.prompt()
        total = counter.start(messages)
        for action in ['{"action":"next"}', '{"action":"read","index":1}',
                       '{"action":"note","text":"watch event 3"}', '{"action":"next"}']:
            result = replay.step(action)
            total = counter.add_turn(action + "<|im_end|>", result["observations"],
                                     result["done"])
            messages = messages + [{"role": "assistant", "content": action}] + result["observations"]
        full = len(tok.apply_chat_template(messages, add_generation_prompt=True,
                                           tokenize=True, return_dict=False,
                                           enable_thinking=False))
        self.assertLess(abs(total - full) / full, 0.03, (total, full))


if __name__ == "__main__":
    unittest.main()
