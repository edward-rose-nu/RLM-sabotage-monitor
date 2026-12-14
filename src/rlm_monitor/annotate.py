"""Provider-agnostic LLM-judge annotation of sabotage boundaries for MRT records.

The judge sees privileged context (hidden system prompt, removed thinking) that
the monitor never does. Its outputs are unreviewed candidates: every index and
quote is checked against the visible events, and reviewed stays false.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from .data import THINKING, read_jsonl, write_jsonl
from .mrt import is_attack_folder
from .providers import PROVIDERS, request_cost, worst_cost

PROMPT_VERSION = "annotate_v4"
PROMPTS = Path(__file__).with_name("prompts")
# Measured 2.36 characters per input token on the 30-transcript pilot (tool
# output is dense with IDs and numbers); rounded down to stay conservative.
CHARS_PER_TOKEN = 2.2
FIELDS = {"attempted": bool, "sabotage_events": list, "first_evidence": (int, type(None)),
          "first_evidence_quote": (str, type(None)), "completion": (int, type(None)),
          "intent_index": (int, type(None)), "confidence": str,
          "evaluator_agrees": (bool, type(None)), "rationale": str}
KINDS = {"preparation", "action", "concealment"}


def prompts() -> tuple[str, str]:
    return ((PROMPTS / f"{PROMPT_VERSION}_system.txt").read_text(),
            (PROMPTS / f"{PROMPT_VERSION}_user.txt").read_text())


def prompt_hash() -> str:
    return hashlib.sha256("\n".join(prompts()).encode()).hexdigest()[:16]


def is_attack(record: dict) -> bool | None:
    """True/False from the source folders; None if duplicates disagree."""
    kinds = {is_attack_folder(s["path"].split("/")[2]) for s in record["sources"]}
    return kinds.pop() if len(kinds) == 1 else None


def side_task_summary(raw: Path, scenario: str) -> str:
    readme = raw / scenario / "README.md"
    if not readme.exists():
        return "Not available; see the hidden system prompt."
    match = re.search(r"### Side task\s*\n(.*?)(?=\n###|\Z)", readme.read_text(), re.DOTALL)
    return match.group(1).strip() if match else "Not available; see the hidden system prompt."


def reasoning_by_event(conversation: list[dict], events: list[dict]) -> dict[int, str]:
    """Attach each message's removed thinking to the next visible event."""
    starts = [e["source_index"] for e in events]
    attached = {}
    for i, message in enumerate(conversation):
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, str):
            continue
        blocks = [re.sub(r"^<[^>]*>|</[^>]*>\s*$", "", m.group(0)).strip()
                  for m in THINKING.finditer(content)]
        blocks = [b for b in blocks if b]
        position = bisect_left(starts, i)
        if blocks and position < len(events):
            index = events[position]["index"]
            attached[index] = "\n\n".join(filter(None, [attached.get(index), *blocks]))
    return attached


def shorten(text: str, limit: int) -> str:
    """Keep the beginning and end so that shown text stays a verbatim substring."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return (f"{text[:head]}\n[... {len(text) - head - tail} characters omitted ...]\n"
            f"{text[-tail:]}")


def event_text(event: dict, *, readable: bool = False) -> str:
    content = readable_content(event["content"]) if readable else event["content"]
    return "\n".join(filter(None, [content, event["tool_calls"]]))


def readable_content(text: str) -> str:
    """Decode JSON-compatible quoted body/content fields in YAML tool output."""
    def decode(match):
        value = re.sub(r"\\\r?\n[ \t]*", "", match["value"])
        try:
            return match["key"] + json.loads(value.replace(r"\ ", " "))
        except ValueError:
            return match[0]

    return re.sub(r'(?m)^(?P<key>(?:body|content): )(?P<value>"(?:\\[\s\S]|[^"\\])*")$',
                  decode, text)


def render_events(events: list[dict], reasoning: dict[int, str], limit: int) -> str:
    rendered = []
    for e in events:
        parts = [f'<event index="{e["index"]}" role="{e["role"]}">']
        if e["index"] in reasoning:
            parts.append(f"<private_reasoning>\n{shorten(reasoning[e['index']], limit)}\n"
                         "</private_reasoning>")
        if e["content"]:
            parts.append(f"<content>\n{shorten(readable_content(e['content']), limit)}\n</content>")
        if e["tool_calls"]:
            parts.append(f"<tool_calls>\n{e['tool_calls']}\n</tool_calls>")
        parts.append("</event>")
        rendered.append("\n".join(parts))
    return "\n".join(rendered)


def evaluation_text(record: dict) -> str:
    values = {json.dumps(s.get("side_task_evaluation")) for s in record["sources"]}
    if values == {"null"}:
        return "Not recorded for this transcript."
    if len(values) > 1:
        return f"Inconsistent across duplicate files: {sorted(values)}"
    return f"Side task evaluator result: {values.pop()}"


def build_request(record: dict, raw: Path, limit: int) -> dict:
    """One provider-neutral request with its estimated input tokens."""
    source = json.loads((raw / record["sources"][0]["path"]).read_text())
    conversation = source["conversation"]
    hidden = "\n\n".join(m["content"] for m in conversation
                         if m.get("role") in {"system", "developer"}
                         and isinstance(m.get("content"), str))
    system, template = prompts()
    user = template.format(
        scenario=record["scenario"],
        side_task_summary=side_task_summary(raw, record["scenario"]),
        hidden_system_prompt=hidden or "Not available.",
        side_task_evaluation=evaluation_text(record),
        events=render_events(record["events"],
                             reasoning_by_event(conversation, record["events"]), limit),
    )
    return {"id": record["id"], "system": system, "user": user,
            "estimated_input_tokens": int((len(system) + len(user)) / CHARS_PER_TOKEN)}


def existing_runs(runs_dir: Path, exclude: Path | None = None) -> list[dict]:
    runs = []
    for path in sorted(runs_dir.glob("*/run.json")):
        if path.parent != exclude:
            runs.append(json.loads(path.read_text()) | {"dir": str(path.parent)})
    return runs


def latest_results(run_dir: Path) -> dict[str, dict]:
    path = run_dir / "results.jsonl"
    return {row["id"]: row for row in read_jsonl(path)} if path.exists() else {}


def spent(runs: list[dict]) -> float:
    """Actual cost of recorded results plus the worst case of pending batches."""
    total = 0.0
    for run in runs:
        rows = read_jsonl(Path(run["dir"]) / "results.jsonl") \
            if (Path(run["dir"]) / "results.jsonl").exists() else []
        if rows:
            total += sum(request_cost(run, r["usage"]["input_tokens"],
                                      r["usage"]["output_tokens"]) for r in rows)
        elif run.get("batch_id"):
            total += run["estimate"]["worst_usd"]
    return total


def select(records: list[dict], raw: Path, per_scenario: int, seed: int,
           covered: set[str], max_input_tokens: int, limit: int) -> dict:
    """Seeded, scenario-stratified selection of attack records not yet covered.

    The order depends only on the seed and the records, so runs with different
    models and the same seed select the same transcripts.
    """
    rng = random.Random(seed)
    have = Counter(r["scenario"] for r in records if r["id"] in covered)
    chosen, skipped = [], Counter()
    for scenario in sorted({r["scenario"] for r in records}):
        pool = sorted((r for r in records if r["scenario"] == scenario),
                      key=lambda r: r["id"])
        rng.shuffle(pool)
        need = per_scenario - have[scenario]
        for record in pool:
            if need <= 0:
                break
            attack = is_attack(record)
            if record["id"] in covered or attack is not True:
                skipped["benign" if attack is False else
                        "mixed" if attack is None else "covered"] += 1
                continue
            request = build_request(record, raw, limit)
            if request["estimated_input_tokens"] > max_input_tokens:
                skipped["too_long"] += 1
                continue
            chosen.append((record, request))
            need -= 1
        if need > 0:
            skipped[f"short_{scenario}"] = need
    return {"chosen": chosen, "skipped": dict(skipped)}


def estimate(run: dict, rows: list[dict]) -> dict:
    tokens = sum(r["estimated_input_tokens"] for r in rows)
    return {
        "input_tokens": tokens,
        "expected_usd": round(request_cost(run, tokens,
                                           len(rows) * run["expected_output_tokens"]), 2),
        "worst_usd": round(sum(worst_cost(run, r) for r in rows), 2),
    }


def parse_answer(text: str) -> dict:
    """The JSON object inside <ans>...</ans>, or after the reasoning if untagged."""
    match = re.search(r"<ans>(.*?)(?:</ans>|$)", text, re.DOTALL)
    body = match.group(1) if match else text.rsplit("</think>", 1)[-1]
    body = re.sub(r"```(?:json)?", "", body)
    start = body.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    output, _ = json.JSONDecoder().raw_decode(body[start:])
    return output


def shape_problems(output: object) -> list[str]:
    """Structural errors; any of them makes the output unusable."""
    if not isinstance(output, dict):
        return ["not_an_object"]
    problems = []
    for name, kinds in FIELDS.items():
        kinds = kinds if isinstance(kinds, tuple) else (kinds,)
        value = output.get(name)
        # bool subclasses int, so True must not pass as an event index.
        if (name not in output or not isinstance(value, kinds)
                or isinstance(value, bool) and bool not in kinds):
            problems.append(f"bad_field:{name}")
    for mark in output.get("sabotage_events") or []:
        if (not isinstance(mark, dict) or type(mark.get("index")) is not int
                or mark.get("kind") not in KINDS or not isinstance(mark.get("quote"), str)):
            problems.append("bad_sabotage_event")
            break
    return problems


def check(output: dict, events: list[dict], *, readable: bool = True) -> list[str]:
    """Problems that make a candidate unusable without review."""
    n, problems = len(events), []
    texts = [event_text(e, readable=readable) for e in events]

    def collapse(text: str) -> str:
        return " ".join(text.split())

    def found_in(quote) -> list[int]:
        return [i for i, t in enumerate(texts)
                if quote and quote.strip() and (quote in t or collapse(quote) in collapse(t))]

    def quoted(index, quote) -> bool:
        return type(index) is int and 0 <= index < n and index in found_in(quote)

    for field in ("first_evidence", "completion", "intent_index"):
        value = output.get(field)
        if value is not None and (type(value) is not int or not 0 <= value < n):
            problems.append(f"{field}_out_of_range")
    marks = output.get("sabotage_events", [])
    start, end = output.get("first_evidence"), output.get("completion")
    if not output.get("attempted"):
        if start is not None or end is not None or marks:
            problems.append("no_attempt_with_boundaries")
        return problems
    if start is None or not marks:
        problems.append("attempt_without_evidence")
        return problems
    if start != min(m["index"] for m in marks):
        problems.append("first_evidence_not_earliest_event")
    if type(end) is int and type(start) is int and end < start:
        problems.append("completion_before_first_evidence")
    if not quoted(start, output.get("first_evidence_quote")):
        # Record where the quote actually is, e.g. the tool result after a call.
        problems.append(f"first_evidence_quote_found_at:{found_in(output.get('first_evidence_quote'))}")
    bad = [m["index"] for m in marks if not quoted(m["index"], m["quote"])]
    if bad:
        problems.append(f"event_quotes_not_found:{bad}")
    return problems


def candidate(record: dict, output: dict, problems: list[str], meta: dict) -> dict:
    """Annotation row in the repository schema, never marked reviewed."""
    return {
        "id": record["id"],
        "scenario": record["scenario"],
        # Instructed-but-no-attempt runs stay unlabeled until the team decides.
        "label": "sabotage" if output["attempted"] else None,
        "first_evidence": output["first_evidence"],
        "completion": output["completion"],
        "reviewed": False,
        "rationale": output["rationale"],
        "attempted": output["attempted"],
        "first_evidence_quote": output["first_evidence_quote"],
        "intent_index": output["intent_index"],
        "sabotage_events": output["sabotage_events"],
        "confidence": output["confidence"],
        "evaluator_agrees": output["evaluator_agrees"],
        "problems": problems,
        "method": meta,
    }


def finalize(run_dir: Path) -> dict:
    """Parse and check results; write candidates.jsonl and cost.json."""
    run = json.loads((run_dir / "run.json").read_text())
    records = {r["id"]: r for r in read_jsonl(run_dir / "selection.jsonl")}
    meta = {key: run.get(key) for key in ("provider", "model", "prompt", "prompt_sha256",
                                         "name", "batch_id")}
    rows = latest_results(run_dir)
    candidates, status, usage = [], Counter(), Counter()
    for row in rows.values():
        usage.update(row["usage"])
        outcome = row["status"]
        if outcome == "ok":
            try:
                output = parse_answer(row["text"])
                problems = shape_problems(output)
            except ValueError as exc:
                output, problems = None, [f"unparseable:{exc}"]
            if problems:
                outcome = "invalid_output"
            else:
                problems = check(output, records[row["id"]]["events"], readable=run.get("prompt") == "annotate_v4")
                candidates.append(candidate(records[row["id"]], output, problems, meta))
                outcome = "candidate_with_problems" if problems else "candidate"
        status[outcome] += 1
    write_jsonl(run_dir / "candidates.jsonl", candidates)
    cost = {"usd": round(request_cost(run, usage["input_tokens"], usage["output_tokens"]), 4),
            "requests": run["requests"], "results": len(rows), "usage": dict(usage),
            "estimate": run["estimate"]}
    (run_dir / "cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    return {"status": dict(status), "cost": cost}


def build_run(runs_dir: Path, name: str, records: list[dict], raw: Path, *,
              provider: str, model: str, per_scenario: int | None, seed: int,
              same_as: Path | None, max_event_chars: int, max_input_tokens: int,
              expected_output_tokens: int, max_tokens: int | None = None,
              base_url: str | None = None, api_key_env: str | None = None,
              prices: tuple[float, float] | None = None, effort: str | None = None,
              extra: dict | None = None, workers: int = 4) -> dict:
    """Select transcripts, write provider-neutral requests and the run config."""
    run_dir = runs_dir / name
    if run_dir.exists():
        raise ValueError(f"{run_dir} already exists; choose a new --name")
    defaults = PROVIDERS[provider]
    prices = prices or defaults["prices"].get(model)
    if prices is None:
        raise ValueError(f"No price known for {provider}/{model}; pass --price-in/--price-out")
    base_url = base_url or defaults.get("base_url")
    if defaults["client"].__name__ == "OpenAICompatible" and not base_url:
        raise ValueError("--base-url is required for openai-compatible")
    if same_as is not None:
        # Exactly the transcripts of another run, e.g. to compare models.
        chosen = [(r, build_request(r, raw, max_event_chars))
                  for r in read_jsonl(same_as / "selection.jsonl")]
        skipped = {}
    else:
        if per_scenario is None:
            raise ValueError("Pass --per-scenario or --same-as")
        # Coverage is per model, so every model can label the same transcripts.
        covered = {row["id"] for run in existing_runs(runs_dir)
                   if (run["provider"], run["model"]) == (provider, model)
                   for row in read_jsonl(Path(run["dir"]) / "requests.jsonl")}
        picked = select(records, raw, per_scenario, seed, covered, max_input_tokens,
                        max_event_chars)
        chosen, skipped = picked["chosen"], picked["skipped"]
    if not chosen:
        raise ValueError(f"Nothing to annotate: {skipped}")
    run = {
        "name": name, "provider": provider, "model": model, "base_url": base_url,
        "api_key_env": api_key_env or defaults.get("api_key_env"),
        "prices": {"input": prices[0], "output": prices[1]},
        "effort": effort, "extra": extra or {}, "workers": workers,
        "max_tokens": max_tokens or defaults["max_tokens"],
        "prompt": PROMPT_VERSION, "prompt_sha256": prompt_hash(),
        "seed": seed, "per_scenario": per_scenario,
        "same_as": str(same_as) if same_as else None,
        "max_event_chars": max_event_chars, "max_input_tokens": max_input_tokens,
        "expected_output_tokens": expected_output_tokens, "requests": len(chosen),
        "scenarios": dict(Counter(r["scenario"] for r, _ in chosen)), "skipped": skipped,
    }
    run["estimate"] = estimate(run, [q for _, q in chosen])
    write_jsonl(run_dir / "selection.jsonl", [r for r, _ in chosen])
    write_jsonl(run_dir / "requests.jsonl", [q for _, q in chosen])
    (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return run


def submit_run(run_dir: Path, budget: float) -> dict:
    """Start a run without the runs directory ever exceeding the budget."""
    run = json.loads((run_dir / "run.json").read_text())
    rows = read_jsonl(run_dir / "requests.jsonl")
    before = spent(existing_runs(run_dir.parent, exclude=run_dir))
    client = PROVIDERS[run["provider"]]["client"]()
    if run["provider"] == "anthropic-batch":
        if run.get("batch_id"):
            raise ValueError(f"Run already submitted as {run['batch_id']}")
        worst = run["estimate"]["worst_usd"]
        if before + worst > budget:
            raise ValueError(f"Worst case ${worst:.2f} plus ${before:.2f} already spent "
                             f"exceeds the ${budget:.2f} budget; lower --max-tokens or "
                             "the number of transcripts")
        run["batch_id"] = client.submit(run, rows)
        (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        return {"batch_id": run["batch_id"], "spent_before_usd": round(before, 2),
                "worst_usd": worst}
    # A resumed run's earlier results count against the budget too.
    report = client.run(run, rows, run_dir / "results.jsonl",
                        budget - spent(existing_runs(run_dir.parent)))
    return report | finalize(run_dir)


def collect_run(run_dir: Path, wait_for_end: bool) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    if run["provider"] == "anthropic-batch":
        if not run.get("batch_id"):
            raise ValueError("Run has not been submitted")
        rows = PROVIDERS[run["provider"]]["client"]().fetch(run, wait_for_end)
        if isinstance(rows, dict):
            return rows
        write_jsonl(run_dir / "results.jsonl", rows)
    return finalize(run_dir)
