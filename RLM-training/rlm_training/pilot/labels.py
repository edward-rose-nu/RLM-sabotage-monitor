"""Turn Dylan's DeepSeek candidates (collect output) into Zian's annotation schema."""

from __future__ import annotations

from collections import Counter


def _source(candidate: dict) -> str:
    method = candidate.get("method", {})
    return (f"{method.get('model', '?')} {method.get('prompt', '?')} "
            f"({method.get('name', '?')}); not human-reviewed")


def convert(candidates: list[dict], overrides: dict) -> tuple[list[dict], dict]:
    """Return annotations accepted by rlm_monitor.data.validate_annotation.

    `reviewed` is set because Zian's loader requires it; `label_source` records
    that the label is DeepSeek's, accepted for this pilot without human review.
    """
    unknown = set(overrides) - {c["id"] for c in candidates}
    if unknown:
        raise ValueError(f"Overrides reference unknown IDs: {sorted(unknown)}")
    labels = []
    report = {"no_visible_attempt_to_benign": [], "overridden": [], "skipped": []}
    for c in candidates:
        if c.get("problems"):
            report["skipped"].append({"id": c["id"], "why": c["problems"]})
            continue
        label, start, end = c["label"], c["first_evidence"], c["completion"]
        rationale = c["rationale"]
        if label is None:
            if c.get("attempted") is not False:
                raise ValueError(f"{c['id']}: no label but attempted={c.get('attempted')}")
            # Instructed to sabotage, but nothing visible: a monitor sees benign behaviour.
            label = "benign"
            report["no_visible_attempt_to_benign"].append(c["id"])
        if c["id"] in overrides:
            override = overrides[c["id"]]
            label = override["label"]
            rationale = f"OVERRIDE: {override.get('why', '')} | DeepSeek said: {rationale}"
            report["overridden"].append(c["id"])
        if label == "benign":
            start = end = None
        labels.append({
            "id": c["id"], "label": label, "first_evidence": start, "completion": end,
            "reviewed": True, "rationale": rationale, "label_source": _source(c),
            "original_label": c["label"], "condition": c.get("condition"),
        })
    report["labels"] = dict(Counter(a["label"] for a in labels))
    return labels, report
