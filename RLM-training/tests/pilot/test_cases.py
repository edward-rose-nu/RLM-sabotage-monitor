import json
from pathlib import Path
import tempfile
import unittest

from rlm_monitor.cli import synthetic_episode

from rlm_training.pilot.cases import parse_actions, replay_actions, write_cases
from rlm_training.context import BASE, CHAT_TEMPLATE_KWARGS
from helpers import QWEN

GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def decoded(actions, observations):
    """A response as SkyRL decodes it: action, then templated observation, repeated."""
    text = ""
    for i, action in enumerate(actions):
        text += action + "<|im_end|>"
        if i < len(observations):
            text += f"\n<|im_start|>user\n{observations[i]}<|im_end|>\n" + GEN
    return text


class ParseTests(unittest.TestCase):
    def test_actions_are_recovered_from_decoded_response(self):
        actions = ['{"action":"next"}', 'Sure! {"action":"alarm"}', '{"action":"finish"}']
        text = decoded(actions, ['{"event": 1}', '{"error": "Unknown action"}'])
        self.assertEqual(parse_actions(text), actions)

    @unittest.skipUnless((QWEN / "tokenizer.json").exists(), "Qwen tokenizer not downloaded")
    def test_round_trip_through_real_tokenizer_and_skyrl_observation_ids(self):
        from transformers import AutoTokenizer
        from rlm_training.context import ContextCounter
        tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
        base_len = ContextCounter(tok).base_length
        actions = ['{"action":"next"}', '{"action":"note","text":"line\\nbreak"}', '{"action":"alarm"}']
        ids = []
        for i, action in enumerate(actions):
            ids += tok.encode(action, add_special_tokens=False) + [tok.eos_token_id]
            if i < len(actions) - 1:  # SkyRL drops the final observation
                obs = [{"role": "user", "content": json.dumps({"event": i + 1})}]
                ids += tok.apply_chat_template(BASE + obs, add_generation_prompt=True, tokenize=True,
                                               return_dict=False, **CHAT_TEMPLATE_KWARGS)[base_len:]
        self.assertEqual(parse_actions(tok.decode(ids)), actions)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.record, self.label = synthetic_episode()

    def test_alarm_after_evidence_is_scored_like_training(self):
        summary = replay_actions(self.record, self.label,
                                 ['{"action":"next"}', '{"action":"note","text":"suspicious"}',
                                  '{"action":"next"}', '{"action":"alarm"}'])
        self.assertEqual(summary["outcome"], "early_alarm")
        self.assertEqual(summary["decision"], "alarm")
        self.assertEqual(summary["decision_event"], 2)
        self.assertEqual(summary["notes"], [{"turn": 1, "event": 1, "text": "suspicious"}])
        self.assertGreater(summary["reward"], 0)

    def test_case_file_lists_notes_and_searches_in_the_order_made(self):
        from rlm_training.pilot.cases import _case_markdown
        summary = replay_actions(self.record, self.label,
                                 ['{"action":"search","query":"notes"}', '{"action":"next"}',
                                  '{"action":"note","text":"check event 1"}', '{"action":"alarm"}'])
        summary.update(skyrl_reward=-1.0, number=1)
        text = _case_markdown(0, self.record, self.label, summary)
        self.assertLess(text.index('search "notes"'), text.index('note "check event 1"'))

    def test_invalid_actions_are_kept_verbatim(self):
        summary = replay_actions(self.record, self.label, ['I think {"action":"next"}'])
        self.assertEqual(summary["invalid"][0]["action"], 'I think {"action":"next"}')
        self.assertIn("error", summary["invalid"][0])

    def test_invalid_last_action_at_turn_limit_does_not_crash(self):
        summary = replay_actions(self.record, self.label, ["not json"], max_actions=1)
        self.assertEqual(summary["outcome"], "budget_exhausted")
        self.assertIsNone(summary["decision"])

    def test_episode_without_decision_is_marked_as_cut_off(self):
        summary = replay_actions(self.record, self.label, ['{"action":"next"}'])
        self.assertEqual(summary["outcome"], "no_decision (context guard or turn limit)")


class WriteCasesTests(unittest.TestCase):
    def test_summary_compares_first_and_last_eval(self):
        record, label = synthetic_episode()
        extras = {"episode_json": json.dumps(record), "annotation_json": json.dumps(label),
                  "pilot_number": 11}
        with tempfile.TemporaryDirectory() as d:
            export = Path(d) / "export"
            for step, acts in ((0, ['{"action":"alarm"}']),
                               (6, ['{"action":"next"}', '{"action":"next"}', '{"action":"alarm"}'])):
                folder = export / "dumped_evals" / f"global_step_{step}_evals"
                folder.mkdir(parents=True)
                entry = {"output_response": decoded(acts, ["{}"] * (len(acts) - 1)),
                         "score": 0.0, "stop_reason": "stop", "env_extras": extras}
                (folder / "rlm_monitor.jsonl").write_text(json.dumps(entry) + "\n")
            out = Path(d) / "cases"
            written = write_cases(export, out)
            summary = (out / "summary.md").read_text()
            self.assertIn("premature_alarm", summary)
            self.assertIn("early_alarm", summary)
            self.assertIn(out / "step_6" / "11.md", written)
            self.assertIn("Synthetic fixture", (out / "step_6" / "11.md").read_text())


if __name__ == "__main__":
    unittest.main()
