"""LLM providers for annotation, all writing one provider-neutral result format.

A result row is {"id", "status", "text", "usage": {"input_tokens",
"output_tokens"}, "detail"} with status ok | refusal | truncated | error.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from .data import read_jsonl

RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}


def request_cost(run: dict, input_tokens: int, output_tokens: int) -> float:
    prices = run["prices"]
    return input_tokens / 1e6 * prices["input"] + output_tokens / 1e6 * prices["output"]


def worst_cost(run: dict, row: dict) -> float:
    """Cost if this request's response used every allowed output token."""
    return request_cost(run, row["estimated_input_tokens"], run["max_tokens"])


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class AnthropicBatch:
    """Message Batches: submitted at once, so the budget check is up front."""

    def params(self, run: dict, row: dict) -> dict:
        params = {"model": run["model"], "max_tokens": run["max_tokens"],
                  "system": row["system"],
                  "messages": [{"role": "user", "content": row["user"]}]}
        if run.get("effort"):
            params["output_config"] = {"effort": run["effort"]}
        return params | run.get("extra", {})

    def submit(self, run: dict, rows: list[dict]) -> str:
        import anthropic

        batch = anthropic.Anthropic().messages.batches.create(requests=[
            {"custom_id": row["id"], "params": self.params(run, row)} for row in rows])
        return batch.id

    def fetch(self, run: dict, wait_for_end: bool) -> list[dict] | dict:
        """Result rows once the batch has ended, else its current status."""
        import anthropic

        client = anthropic.Anthropic()
        while True:
            batch = client.messages.batches.retrieve(run["batch_id"])
            if batch.processing_status == "ended" or not wait_for_end:
                break
            time.sleep(60)
        if batch.processing_status != "ended":
            return {"status": batch.processing_status,
                    "counts": batch.request_counts.to_dict()}
        rows = []
        for item in client.messages.batches.results(run["batch_id"]):
            row = {"id": item.custom_id, "text": "", "detail": None,
                   "usage": {"input_tokens": 0, "output_tokens": 0}}
            if item.result.type != "succeeded":
                rows.append(row | {"status": "error",
                                   "detail": f"{item.result.type}: "
                                             f"{getattr(item.result, 'error', '')}"})
                continue
            message = item.result.message
            usage = message.usage
            row["usage"] = {
                "input_tokens": (usage.input_tokens + (usage.cache_read_input_tokens or 0)
                                 + (usage.cache_creation_input_tokens or 0)),
                "output_tokens": usage.output_tokens,
            }
            row["text"] = "".join(b.text for b in message.content if b.type == "text")
            status = {"end_turn": "ok", "max_tokens": "truncated",
                      "refusal": "refusal"}.get(message.stop_reason, "error")
            details = getattr(message, "stop_details", None)
            row["detail"] = details.to_dict() if details is not None else message.stop_reason
            rows.append(row | {"status": status})
        return rows


class OpenAICompatible:
    """Any /chat/completions endpoint (OpenAI, OpenRouter, Gemini, vLLM, ...).

    Requests run as they are scheduled, so spending stops at the budget: each
    in-flight request reserves its worst-case cost until its usage is known.
    """

    def call(self, run: dict, row: dict) -> dict:
        body = {"model": run["model"], "max_tokens": run["max_tokens"],
                "messages": [{"role": "system", "content": row["system"]},
                             {"role": "user", "content": row["user"]}]}
        body |= run.get("extra", {})
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(run["api_key_env"]) if run.get("api_key_env") else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = run["base_url"].rstrip("/") + "/chat/completions"
        result = {"id": row["id"], "text": "", "detail": None,
                  "usage": {"input_tokens": 0, "output_tokens": 0}}
        for attempt in range(6):
            request = urllib.request.Request(url, json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    payload = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRYABLE or attempt == 5:
                    return result | {"status": "error",
                                     "detail": f"HTTP {exc.code}: {exc.read()[:500]!r}"}
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == 5:
                    return result | {"status": "error", "detail": str(exc)}
            time.sleep(min(60, 2 ** attempt))
        usage = payload.get("usage") or {}
        result["usage"] = {"input_tokens": usage.get("prompt_tokens", 0),
                           "output_tokens": usage.get("completion_tokens", 0)}
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason")
        result["text"] = message.get("content") or ""
        if message.get("refusal") or finish == "content_filter":
            return result | {"status": "refusal",
                             "detail": message.get("refusal") or finish}
        status = {"stop": "ok", "length": "truncated"}.get(finish, "ok" if result["text"]
                                                           else "error")
        return result | {"status": status, "detail": finish}

    def run(self, run: dict, rows: list[dict], results_path: Path,
            budget_left: float) -> dict:
        # Errors are retried on a rerun; the last row per id is the one used.
        done = ({r["id"] for r in read_jsonl(results_path) if r["status"] != "error"}
                if results_path.exists() else set())
        pending = [row for row in rows if row["id"] not in done]
        lock = threading.Lock()
        state = {"spent": 0.0, "reserved": 0.0, "stopped": 0}

        def work(row: dict, reserve: float) -> None:
            try:
                result = self.call(run, row)
            except Exception as exc:  # e.g. a malformed response body
                result = {"id": row["id"], "status": "error", "text": "", "detail": repr(exc),
                          "usage": {"input_tokens": 0, "output_tokens": 0}}
            cost = request_cost(run, result["usage"]["input_tokens"],
                                result["usage"]["output_tokens"])
            with lock:
                state["reserved"] -= reserve
                state["spent"] += cost
                append_jsonl(results_path, result)

        with ThreadPoolExecutor(run.get("workers", 4)) as pool:
            running = set()
            for index, row in enumerate(pending):
                reserve = worst_cost(run, row)
                while True:
                    with lock:
                        fits = state["spent"] + state["reserved"] + reserve <= budget_left
                        if fits:
                            state["reserved"] += reserve
                    if fits or not running:
                        break
                    _, running = wait(running, return_when=FIRST_COMPLETED)
                if not fits:
                    state["stopped"] = len(pending) - index
                    break
                running.add(pool.submit(work, row, reserve))
            wait(running)
        return {"ran": len(pending) - state["stopped"], "skipped_done": len(done),
                "stopped_at_budget": state["stopped"], "spent_usd": round(state["spent"], 4)}


# Defaults per provider; prices are USD per million (input, output) tokens.
PROVIDERS = {
    "anthropic-batch": {
        "client": AnthropicBatch, "api_key_env": "ANTHROPIC_API_KEY", "max_tokens": 16000,
        # Message Batches rates, checked 2026-11-04.
        "prices": {"claude-sonnet-5-5": (1.00, 5.00), "claude-opus-5-5": (2.00, 10.00),
                   "claude-fable-5-1": (5.00, 25.00)},
    },
    "deepseek": {
        "client": OpenAICompatible, "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        # Thinking is on by default; its share of max_tokens is undocumented.
        "max_tokens": 32000,
        # Peak, cache-miss rates checked 2026-11-04; off-peak is half.
        "prices": {"deepseek-flash": (0.30, 1.20), "deepseek-v4-pro": (1.32, 3.96)},
    },
    "openai-compatible": {"client": OpenAICompatible, "max_tokens": 16000, "prices": {}},
}
