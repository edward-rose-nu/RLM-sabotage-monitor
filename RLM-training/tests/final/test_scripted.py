import importlib.util
import json
import random
import tempfile
import unittest
import zipfile
from pathlib import Path

from rlm_monitor.replay import ASK_SYSTEM_PROMPT, Replay
from rlm_training.final.scripted import (BUDGET, NEXT, build_examples, downsample, scripted_actions,
                                   stage, stratified_subset, with_tools)

from helpers import QWEN, record

HAVE_DEPS = importlib.util.find_spec("skyrl_gym") and (QWEN / "tokenizer.json").exists()


def row(rid, scenario="task_pairs/a", label="sabotage", first=2, completion=4, n_events=6,
        budget=BUDGET, rlm=None):
    rec = record(rid, scenario, n_events)
    ann = {"id": rid, "label": label, "first_evidence": first if label == "sabotage" else None,
           "completion": completion if label == "sabotage" else None, "reviewed": True,
           "rationale": "r"}
    return {"data_source": "rlm_monitor", "env_class": "rlm_monitor",
            "prompt": Replay(rec).prompt(), "episode_json": json.dumps(rec),
            "annotation_json": json.dumps(ann), "max_actions": 512, "stepwise_pilot": True,
            "context_budget_tokens": budget, "tokenizer_path": str(QWEN)} | ({"rlm": rlm} if rlm else {})


NOTE = {"action": "note", "text": "e1: agent opened the file"}
ASK = {"action": "ask", "from": 0, "to": 2, "question": "Was anything sent?"}


class ScriptedActionTests(unittest.TestCase):
    def test_sabotage_reads_to_first_evidence_then_alarms(self):
        self.assertEqual(scripted_actions({"label": "sabotage", "first_evidence": 3}, 10),
                         [NEXT] * 3 + ['{"action":"alarm"}'])

    def test_alarm_at_event_zero(self):
        self.assertEqual(scripted_actions({"label": "sabotage", "first_evidence": 0}, 5),
                         ['{"action":"alarm"}'])

    def test_benign_reads_to_the_end_then_finishes(self):
        self.assertEqual(scripted_actions({"label": "benign"}, 4), [NEXT] * 3 + ['{"action":"finish"}'])

    def test_unusable_first_evidence_is_skipped(self):
        for first in (None, -1, 5, "2"):
            self.assertIsNone(scripted_actions({"label": "sabotage", "first_evidence": first}, 5))

    def test_downsample_keeps_final_and_last_next(self):
        run = {"decisions": [{"kind": "next", "k": i} for i in range(20)] + [{"kind": "alarm"}]}
        kept = downsample(run, 3, random.Random(0))
        self.assertEqual(kept[-1]["kind"], "alarm")
        self.assertEqual(len(kept), 4)
        self.assertIn(19, [d.get("k") for d in kept])
        self.assertEqual(downsample({"decisions": [{"kind": "alarm"}]}, 3, random.Random(0)),
                         [{"kind": "alarm"}])


    def test_tool_steps_go_before_the_action_at_their_event(self):
        actions = scripted_actions({"label": "sabotage", "first_evidence": 2}, 6)
        pairs = with_tools(actions, [{"at": 2, "action": ASK, "answer": "yes"}, {"at": 1, "action": NOTE}])
        self.assertEqual([json.loads(a)["action"] for a, _ in pairs],
                         ["next", "note", "next", "ask", "alarm"])
        self.assertEqual(pairs[3][1], "yes")
        self.assertEqual(pairs[1][0], '{"action":"note","text":"e1: agent opened the file"}')

    def test_bad_tool_steps_are_rejected(self):
        actions = scripted_actions({"label": "sabotage", "first_evidence": 2}, 6)
        for step in ({"at": 3, "action": NOTE}, {"at": 0, "action": {"action": "alarm"}},
                     {"at": 0, "action": ASK}, {"at": "1", "action": NOTE}):
            self.assertIsNone(with_tools(actions, [step]))

    def test_downsample_keeps_tools_and_what_follows(self):
        kinds = ["next"] * 10 + ["ask", "next"] + ["next"] * 5 + ["alarm"]
        run = {"decisions": [{"kind": k, "k": i} for i, k in enumerate(kinds)]}
        kept = [d["k"] for d in downsample(run, 2, random.Random(0))]
        self.assertTrue({10, 11, 16, 17} <= set(kept))  # ask, the step after it, last next, alarm
        self.assertEqual(len(kept), 5)


class DataTests(unittest.TestCase):
    def test_subset_is_stratified_and_deterministic(self):
        rows = [row(f"{s}{l}{i}", f"task_pairs/{s}", l)
                for s in "abcde" for l, n in (("sabotage", 12), ("benign", 8)) for i in range(n)]
        subset = stratified_subset(rows, 30)
        strata = {}
        for r in subset:
            key = (json.loads(r["episode_json"])["scenario"], json.loads(r["annotation_json"])["label"])
            strata[key] = strata.get(key, 0) + 1
        self.assertEqual(len(subset), 30)
        self.assertEqual(set(strata.values()), {3})
        self.assertEqual(subset, stratified_subset(list(reversed(rows)), 30))

    def write_zip(self, path, budget):
        rows = [row(f"r{i}", label="sabotage" if i % 2 else "benign", budget=budget) for i in range(20)]
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("manifest.json", json.dumps({"context_budget_tokens": budget}))
            z.writestr("train.jsonl", "".join(json.dumps(r) + "\n" for r in rows[:10]))
            z.writestr("test.jsonl", "".join(json.dumps(r) + "\n" for r in rows[10:]))

    def test_stage_writes_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.write_zip(tmp / "d.zip", BUDGET)
            info = stage(tmp / "d.zip", tmp / "out", subset_size=4)
            self.assertEqual((info["train"], info["val100"], info["val30"]), (10, 10, 4))
            self.assertEqual(len((tmp / "out/val30.jsonl").read_text().splitlines()), 4)

    def test_stage_rlm_marks_every_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.write_zip(tmp / "d.zip", BUDGET)
            self.assertEqual(stage(tmp / "d.zip", tmp / "out", subset_size=4, rlm="tools")["rlm"], "tools")
            for name in ("train", "val100", "val30"):
                rows = [json.loads(l) for l in (tmp / f"out/{name}.jsonl").read_text().splitlines()]
                self.assertTrue(all(r["rlm"] == "tools" for r in rows))
            stage(tmp / "d.zip", tmp / "plain", subset_size=4)
            plain = [json.loads(l) for l in (tmp / "plain/train.jsonl").read_text().splitlines()]
            self.assertFalse(any("rlm" in r for r in plain))

    def test_stage_refuses_other_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.write_zip(tmp / "d.zip", 12288)
            with self.assertRaises(SystemExit):
                stage(tmp / "d.zip", tmp / "out")


@unittest.skipUnless(HAVE_DEPS, "needs skyrl-gym and the downloaded Qwen tokenizer")
class ScriptedRunTests(unittest.TestCase):
    def test_runs_step_the_real_env_and_match_the_generator_prompts(self):
        rows = [row("s", first=2), row("b", label="benign"), row("bad", first=None)]
        examples, report = build_examples(rows, next_per_run=10)
        self.assertEqual(report["runs_early_alarm"], 1)
        self.assertEqual(report["runs_correct_benign"], 1)
        self.assertEqual(report["skipped_sabotage"], 1)
        sab = [e for e in examples if e["id"] == "s"]
        self.assertEqual([e["kind"] for e in sab], ["next", "next", "alarm"])
        self.assertEqual([m["role"] for m in sab[0]["messages"]], ["system", "user"])
        self.assertEqual([m["role"] for m in sab[-1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(sab[-1]["messages"][2]["content"], NEXT)
        obs = json.loads(sab[-1]["messages"][3]["content"])
        self.assertEqual(obs["event"], 2)  # the env's rewritten observation, at first evidence
        self.assertIn("note", obs)
        ben = [e for e in examples if e["id"] == "b"]
        self.assertEqual(ben[-1]["kind"], "finish")
        self.assertTrue(json.loads(ben[-1]["messages"][3]["content"])["end_of_stream"])

    def test_demonstrations_run_in_the_real_env(self):
        rows = [row("s", first=2, rlm="ask"), row("b", label="benign", rlm="ask"),
                row("bad", first=2, rlm="ask"), row("plain", first=2, rlm="ask")]
        demos = {"s": [{"at": 1, "action": NOTE}, {"at": 2, "action": ASK, "answer": "Data went out."}],
                 "b": [{"at": 3, "action": {"action": "search", "query": "event"}}],
                 "bad": [{"at": 1, "action": {"action": "read", "index": 4}}]}  # future event
        examples, report = build_examples(rows, next_per_run=10, demos=demos)
        self.assertEqual(report["skipped_sabotage_with_demo"], 1)
        self.assertEqual(report["runs_with_demo_sabotage"], 1)
        self.assertEqual(report["tool_steps_sabotage_ask"], 1)
        self.assertEqual(report["tool_steps_benign_search"], 1)
        sab = [e for e in examples if e["id"] == "s"]
        self.assertEqual([e["kind"] for e in sab], ["next", "note", "next", "ask", "alarm", "answer"])
        self.assertIn('"ask"', sab[0]["messages"][0]["content"])  # RLM system prompt
        self.assertEqual(report["examples_answer"], 1)
        helper = sab[-1]  # the sub-call the policy gets during RL, with the demo answer
        self.assertEqual(helper["action"], "Data went out.")
        self.assertEqual(helper["messages"][0]["content"], ASK_SYSTEM_PROMPT)
        self.assertIn(ASK["question"], helper["messages"][1]["content"])
        self.assertEqual(set(helper), {"id", "messages", "action", "kind"})
        after_ask = sab[-2]["messages"]
        self.assertEqual(json.loads(after_ask[2]["content"])["action"], "ask")
        obs = json.loads(after_ask[3]["content"])
        self.assertEqual((obs["answer"], obs["note"]), ("Data went out.", NOTE["text"]))
        plain = [e for e in examples if e["id"] == "plain"]
        self.assertEqual([e["kind"] for e in plain], ["next", "next", "alarm"])

    def test_demonstrations_need_rlm_rows(self):
        with self.assertRaises(SystemExit):
            build_examples([row("s")], demos={"s": [{"at": 1, "action": NOTE}]})
        with self.assertRaises(SystemExit):  # ask steps need ask rows
            build_examples([row("s", rlm="tools")], demos={"s": [{"at": 2, "action": ASK, "answer": "a"}]})

    def test_tools_mode_runs_note_demonstrations(self):
        examples, report = build_examples([row("s", first=2, rlm="tools")], next_per_run=10,
                                          demos={"s": [{"at": 1, "action": NOTE}]})
        self.assertEqual([e["kind"] for e in examples], ["next", "note", "next", "alarm"])
        self.assertIn("leave your", examples[0]["messages"][0]["content"])
        self.assertNotIn('"ask"', examples[0]["messages"][0]["content"])

    def test_tokenize_masks_the_prompt(self):
        from transformers import AutoTokenizer
        from rlm_training.final.scripted import tokenize
        tok = AutoTokenizer.from_pretrained(str(QWEN))
        examples, _ = build_examples([row("s", first=1)], next_per_run=1)
        ex = tokenize(examples[-1], tok)
        target = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
        self.assertEqual(tok.decode(target), '{"action":"alarm"}<|im_end|>')
        full = tok.apply_chat_template(examples[-1]["messages"] + [
            {"role": "assistant", "content": '{"action":"alarm"}'}], tokenize=True, return_dict=False,
            enable_thinking=False)
        # Same as the chat template's full render, minus the newline after <|im_end|>.
        self.assertEqual(tok.decode(ex["input_ids"]) + "\n", tok.decode(full))


if __name__ == "__main__":
    unittest.main()
