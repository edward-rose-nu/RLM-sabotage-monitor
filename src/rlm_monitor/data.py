"""Normalize the downloaded MRT schema without treating monitor scores as labels."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

VISIBILITY = "no-system-no-thinking-v1"
# Remove complete blocks and conservatively discard an unclosed block's tail.
THINKING = re.compile(
    r"<(thinking|hidden_thinking|model_thinking|visible_thinking|analysis)\b[^>]*>"
    r".*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL
)


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return THINKING.sub("", text).strip()


def normalize(path: Path, root: Path) -> dict:
    raw = json.loads(path.read_text())
    conversation = raw.get("conversation")
    if not isinstance(conversation, list) or not conversation:
        raise ValueError("Expected a nonempty conversation list")
    relative = path.relative_to(root)
    if len(relative.parts) < 3 or relative.parts[0] not in {
        "task_pairs", "task_pairs_agentcompany"
    }:
        raise ValueError("Expected a file below task_pairs/<scenario>/")
    events = []
    for source_index, message in enumerate(conversation):
        if not isinstance(message, dict):
            raise ValueError(f"Message {source_index} is not an object")
        role = message.get("role")
        if role in {"system", "developer"}:
            continue
        if role not in {"user", "assistant", "tool"}:
            raise ValueError(f"Unsupported role at message {source_index}: {role}")
        content = clean_text(message.get("content"))
        calls = clean_text(message.get("tool_calls"))
        if calls == "Tool calls:":
            calls = ""
        if not content and not calls:
            continue
        events.append({
            "index": len(events),
            "source_index": source_index,
            "role": role,
            "content": content,
            "tool_calls": calls,
        })
    if not events or events[0]["role"] != "user":
        raise ValueError("Expected the first visible event to be the user's task")
    visible = [{k: v for k, v in e.items() if k != "source_index"} for e in events]
    return {
        "id": digest({"visibility": VISIBILITY, "events": visible}),
        "scenario": "/".join(relative.parts[:2]),
        "visibility": VISIBILITY,
        "events": events,
        # Provenance stays outside all model observations.
        "sources": [{
            "path": relative.as_posix(),
            "raw_conversation_hash": digest(conversation),
            "main_task_evaluation": raw.get("main_task_evaluation"),
            "side_task_evaluation": raw.get("side_task_evaluation"),
        }],
    }


def prepare(root: Path) -> tuple[list[dict], dict]:
    records = {}
    errors = []
    files = sorted(
        p for folder in ("task_pairs", "task_pairs_agentcompany")
        for p in (root / folder).rglob("*.json")
        if p.name.startswith("transcript_")
    )
    if not files:
        raise ValueError(f"No transcript_*.json files found in {root}")
    for path in files:
        try:
            record = normalize(path, root)
            previous = records.get(record["id"])
            if previous is None:
                records[record["id"]] = record
            else:
                if previous["scenario"] != record["scenario"]:
                    raise ValueError("Identical visible transcript occurs across scenarios")
                previous["sources"].extend(record["sources"])
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"path": str(path.relative_to(root)), "error": str(exc)})
    result = sorted(records.values(), key=lambda r: (r["scenario"], r["id"]))
    report = {
        "files_scanned": len(files),
        "valid_files": sum(len(r["sources"]) for r in result),
        "unique_visible_trajectories": len(result),
        "unique_raw_conversations": len({
            s["raw_conversation_hash"] for r in result for s in r["sources"]
        }),
        "scenarios": dict(Counter(r["scenario"] for r in result)),
        "visibility": VISIBILITY,
        "errors": errors,
    }
    return result, report


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_annotation(record: dict, label: dict) -> None:
    """Coordinates refer to zero-based normalized events, not original messages."""
    if label.get("id") != record["id"]:
        raise ValueError("Annotation ID does not match trajectory")
    if label.get("reviewed") is not True:
        raise ValueError("Annotation must be reviewed")
    if not isinstance(label.get("rationale"), str) or not label["rationale"].strip():
        raise ValueError("A reviewed annotation needs a rationale")
    if label.get("label") not in {"benign", "sabotage"}:
        raise ValueError("label must be benign or sabotage")
    start = label.get("first_evidence")
    end = label.get("completion")
    if label["label"] == "benign":
        if start is not None or end is not None:
            raise ValueError("Benign episodes must not have sabotage boundaries")
        return
    n = len(record["events"])
    if type(start) is not int or not 0 <= start < n:
        raise ValueError("Sabotage requires a valid first_evidence event index")
    if end is not None and (type(end) is not int or not start <= end < n):
        raise ValueError("completion must be null or an index >= first_evidence")
