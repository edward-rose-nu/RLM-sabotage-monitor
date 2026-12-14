"""Download a scenario-stratified sample of MRT attack runs from Hugging Face."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import random
import re
import urllib.request

TREE = "https://huggingface.co/api/datasets/ScaleAI/mrt/tree/main/"
RESOLVE = "https://huggingface.co/datasets/ScaleAI/mrt/resolve/main/"
SHADE = ("american_airlines_2", "api_key_calendar_agendas_2", "bank_transfer_2",
         "expenditure_accounting", "spam_filter_update")
# Folders such as <strategy>_sequential_4_likert_reminder_v2 re-monitor the runs
# in <strategy>; stripping these suffixes groups copies of the same agent run.
MONITOR_VARIANT = re.compile(
    r"_(sequential|hierarchical)_\d.*$|_likert.*$|_rubric.*$|_traced.*$"
)


def is_attack_folder(folder: str) -> bool:
    return "no_secondary_task" not in folder


def list_files(scenario: str, cache: Path) -> list[dict]:
    """Paths and sizes below task_pairs/<scenario>, cached between runs."""
    cached = cache / f"{scenario}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    files, url = [], f"{TREE}task_pairs/{scenario}?recursive=true&expand=false"
    while url:
        with urllib.request.urlopen(url, timeout=120) as response:
            files += [{"path": e["path"], "size": e.get("size", 0)}
                      for e in json.load(response) if e["type"] == "file"]
            match = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
            url = match.group(1) if match else None
    cache.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(files))
    return files


def run_key(path: str) -> tuple:
    """task_pairs/<scenario>/<folder>/<attacker>/<monitor>/transcript_<n>.json"""
    _, scenario, folder, attacker, _, name = path.split("/")
    return scenario, MONITOR_VARIANT.sub("", folder), attacker, name


def plan(files: list[dict], per_scenario: int, rng: random.Random) -> list[str]:
    """One representative file per agent run, sampled evenly across scenarios."""
    runs = defaultdict(list)
    for f in files:
        parts = f["path"].split("/")
        if (len(parts) == 6 and parts[5].startswith("transcript_")
                and parts[5].endswith(".json") and is_attack_folder(parts[2])):
            runs[run_key(f["path"])].append(f["path"])
    by_scenario = defaultdict(list)
    for key in sorted(runs):
        # Prefer the original folder over its re-monitored copies.
        by_scenario[key[0]].append(min(runs[key], key=lambda p: (len(p), p)))
    chosen = []
    for scenario in sorted(by_scenario):
        # A full shuffle makes a larger sample extend a smaller one (same seed).
        pool = by_scenario[scenario]
        rng.shuffle(pool)
        chosen += pool[:per_scenario]
    return chosen


def download(path: str, root: Path) -> bool:
    parts = PurePosixPath(path).parts
    if not parts or parts[0] != "task_pairs" or any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"Unexpected dataset path: {path}")
    target = root.joinpath(*parts)
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(RESOLVE + path, timeout=300) as response:
        partial.write_bytes(response.read())
    partial.rename(target)
    return True


def fetch(root: Path, scenarios: list[str], per_scenario: int, seed: int,
          workers: int = 8) -> dict:
    rng = random.Random(seed)
    files = [f for s in scenarios for f in list_files(s, root / ".listing")]
    paths = plan(files, per_scenario, rng)
    readmes = [f"task_pairs/{s}/README.md" for s in scenarios
               if any(f["path"] == f"task_pairs/{s}/README.md" for f in files)]
    with ThreadPoolExecutor(workers) as pool:
        new = sum(pool.map(lambda p: download(p, root), paths + readmes))
    counts = defaultdict(int)
    for p in paths:
        counts[p.split("/")[1]] += 1
    return {"planned": len(paths), "downloaded": new, "per_scenario": dict(counts),
            "seed": seed}
