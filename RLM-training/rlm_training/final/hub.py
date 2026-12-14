"""Hand a training run between teammates through a private Hugging Face model repo.

Repo layout (one run per RUN_NAME):
  code/rlm-final-src.tar.gz             source + data, published by scripts/publish_final.py
  warmstart/<tag>/{adapter,merged}/     warm-start LoRA and the model it was merged into
  evals/<tag>/<name>.json               pre-GRPO evals (untrained 2B, warm start)
  runs/<run>/LOCK.json                  who is training: name, start, heartbeat
  runs/<run>/latest_ckpt_global_step.txt  written only after its folder finished uploading
  runs/<run>/checkpoints/global_step_N/ SkyRL checkpoint (the newest 2 are kept)
  runs/<run>/{tensorboard,monitor,evals,logs}/

The token comes from HF_TOKEN (the notebook copies it from Colab Secrets).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import uuid

POINTER = "latest_ckpt_global_step.txt"
STEP_DIR = re.compile(r"^global_step_(\d+)$")
LOG_DIRS = ("tensorboard", "monitor", "evals", "logs")


class LockError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def age_minutes(stamp: str) -> float:
    return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds() / 60


def api_from_env():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ.get("HF_TOKEN"))


def _is_conflict(exc) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in (409, 412)


class Hub:
    def __init__(self, api, repo: str, run: str):
        self.api, self.repo, self.run = api, repo, run
        self.prefix = f"runs/{run}"

    # -- small helpers -------------------------------------------------------
    def read_text(self, path: str) -> str | None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            local = hf_hub_download(self.repo, path, token=self.api.token, force_download=True)
        except EntryNotFoundError:
            return None
        return Path(local).read_text()

    def files(self, under: str = "") -> list[str]:
        return [f for f in self.api.list_repo_files(self.repo) if f.startswith(under)]

    def commit(self, ops, message, parent=None):
        return self.api.create_commit(self.repo, operations=ops, commit_message=message,
                                      parent_commit=parent)

    # -- lock ------------------------------------------------------------------
    def read_lock(self) -> dict | None:
        text = self.read_text(f"{self.prefix}/LOCK.json")
        lock = json.loads(text) if text else None
        return None if not lock or lock.get("released") else lock

    def check_lock(self, name: str, stale_minutes: float) -> str:
        """Read-only check before setup. Raises if someone else is actively training."""
        lock = self.read_lock()
        if lock is None:
            return "free"
        age = age_minutes(lock["heartbeat"])
        if age > stale_minutes:
            return f"stale ({lock['name']}, last heartbeat {age:.0f} min ago)"
        if lock["name"] != name:
            raise LockError(f"{lock['name']} is training {self.run} (started {lock['start']}, "
                            f"heartbeat {age:.0f} min ago). Wait, or use another RUN_NAME.")
        return (f"held by your previous session (heartbeat {age:.0f} min ago); it becomes "
                f"stale after {stale_minutes:.0f} min")

    def acquire(self, name: str, stale_minutes: float, takeover_stale: bool) -> dict:
        from huggingface_hub import CommitOperationAdd
        parent = self.api.repo_info(self.repo).sha
        lock = self.read_lock()
        if lock is not None:
            age = age_minutes(lock["heartbeat"])
            if age <= stale_minutes:
                raise LockError(f"{lock['name']} holds the lock on {self.run} "
                                f"(heartbeat {age:.0f} min ago, stale after {stale_minutes:.0f}).")
            if not takeover_stale:
                raise LockError(f"Stale lock from {lock['name']} (heartbeat {age:.0f} min ago). "
                                "Set TAKEOVER_STALE_LOCK = True to take it over.")
        mine = {"name": name, "session": uuid.uuid4().hex, "start": now(), "heartbeat": now(),
                "took_over_from": lock["name"] if lock else None}
        op = CommitOperationAdd(f"{self.prefix}/LOCK.json", json.dumps(mine, indent=2).encode())
        try:  # parent_commit makes this fail if anyone committed since we read the lock
            self.commit([op], f"{name} takes the {self.run} lock", parent=parent)
        except Exception as exc:
            if _is_conflict(exc):
                raise LockError("Someone else changed the repo while taking the lock; retry.") from exc
            raise
        return mine

    def owns(self, session: str) -> bool:
        lock = self.read_lock()
        return lock is not None and lock.get("session") == session

    def release(self, session: str) -> None:
        from huggingface_hub import CommitOperationAdd
        lock = self.read_lock()
        if lock and lock.get("session") == session:
            lock.update(released=now(), heartbeat=now())
            self.commit([CommitOperationAdd(f"{self.prefix}/LOCK.json",
                                            json.dumps(lock, indent=2).encode())],
                        f"{lock['name']} releases the {self.run} lock")

    # -- checkpoints -----------------------------------------------------------
    def remote_step(self) -> int | None:
        text = self.read_text(f"{self.prefix}/{POINTER}")
        return int(text.strip()) if text and text.strip() else None

    def pull(self, ckpt_dir: Path, run_dir: Path) -> int | None:
        """Download the latest checkpoint and the logs. Returns its step, or None."""
        from huggingface_hub import snapshot_download
        step = self.remote_step()
        patterns = [f"{self.prefix}/{d}/**" for d in LOG_DIRS]
        if step is not None:
            patterns.append(f"{self.prefix}/checkpoints/global_step_{step}/**")
        staging = run_dir / ".hub-download"
        snapshot_download(self.repo, local_dir=staging, allow_patterns=patterns,
                          token=self.api.token)
        remote = staging / self.prefix
        for d in LOG_DIRS:
            if (remote / d).is_dir():
                shutil.copytree(remote / d, run_dir / d, dirs_exist_ok=True)
        if step is not None:
            source = remote / "checkpoints" / f"global_step_{step}"
            if not any(source.rglob("*")):
                raise RuntimeError(f"{POINTER} says {step} but the folder is missing in the repo")
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for old in ckpt_dir.glob("global_step_*"):
                shutil.rmtree(old)  # only the folder the pointer names, or SkyRL's check fails
            shutil.move(str(source), ckpt_dir / f"global_step_{step}")
            (ckpt_dir / POINTER).write_text(str(step))
        shutil.rmtree(staging, ignore_errors=True)
        return step

    def push_checkpoint(self, ckpt_dir: Path, step: int, keep: int = 2) -> None:
        """Folder first (one commit), then the pointer, then prune older folders."""
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        self.api.upload_folder(repo_id=self.repo, folder_path=str(ckpt_dir / f"global_step_{step}"),
                               path_in_repo=f"{self.prefix}/checkpoints/global_step_{step}",
                               commit_message=f"{self.run}: checkpoint global_step_{step}")
        steps = sorted({int(m.group(1)) for f in self.files(f"{self.prefix}/checkpoints/")
                        if (m := STEP_DIR.match(f.split("/")[3]))})
        ops = [CommitOperationAdd(f"{self.prefix}/{POINTER}", str(step).encode())]
        ops += [CommitOperationDelete(f"{self.prefix}/checkpoints/global_step_{s}/", is_folder=True)
                for s in steps if s < step and s not in steps[-keep:]]
        self.commit(ops, f"{self.run}: latest checkpoint is global_step_{step}")

    def push_logs(self, run_dir: Path, session: str | None) -> None:
        """One commit: every log file plus the lock heartbeat (if we still hold it)."""
        from huggingface_hub import CommitOperationAdd
        ops = []
        for d in LOG_DIRS:
            for f in sorted((run_dir / d).rglob("*")) if (run_dir / d).is_dir() else []:
                if f.is_file():
                    ops.append(CommitOperationAdd(f"{self.prefix}/{f.relative_to(run_dir)}", str(f)))
        if session:
            lock = self.read_lock()
            if not lock or lock.get("session") != session:
                raise LockError("Lost the lock: someone took over this run. Stop training.")
            lock["heartbeat"] = now()
            ops.append(CommitOperationAdd(f"{self.prefix}/LOCK.json", json.dumps(lock, indent=2).encode()))
        if ops:
            self.commit(ops, f"{self.run}: logs and heartbeat")


def local_step(ckpt_dir: Path) -> int | None:
    pointer = ckpt_dir / POINTER
    text = pointer.read_text().strip() if pointer.exists() else ""
    return int(text) if text.isdigit() else None


def sync_loop(hub: Hub, ckpt_dir: Path, run_dir: Path, session: str, interval: float,
              stop_file: Path, sleep=time.sleep) -> None:
    """Upload each finished checkpoint and the logs until stop_file appears, then flush."""
    uploaded = hub.remote_step()
    while True:
        stopping = stop_file.exists()
        step = local_step(ckpt_dir)  # SkyRL rewrites this only after the folder is complete
        if step is not None and step != uploaded and (ckpt_dir / f"global_step_{step}").is_dir():
            print(f"[hub] uploading global_step_{step}", flush=True)
            hub.push_checkpoint(ckpt_dir, step)
            uploaded = step
            print(f"[hub] global_step_{step} is in {hub.repo}", flush=True)
        try:
            hub.push_logs(run_dir, session)
        except LockError as exc:
            print(f"[hub] !!!!! {exc}", flush=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "LOST_LOCK").write_text(str(exc))
            return
        except Exception as exc:  # network hiccup: retry next round
            print(f"[hub] log upload failed, will retry: {exc}", flush=True)
        if stopping:
            return
        for _ in range(int(interval)):
            if stop_file.exists():
                break
            sleep(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--run", default="final")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-lock")
    a = sub.add_parser("acquire")
    for q in (c, a):
        q.add_argument("--name", required=True)
        q.add_argument("--stale-minutes", type=float, default=20)
    a.add_argument("--takeover-stale", action="store_true")
    a.add_argument("--session-file", type=Path, required=True)
    r = sub.add_parser("release")
    r.add_argument("--session-file", type=Path, required=True)
    pl = sub.add_parser("pull")
    s = sub.add_parser("sync")
    for q in (pl, s):
        q.add_argument("--ckpt", type=Path, required=True)
        q.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--session-file", type=Path, required=True)
    s.add_argument("--interval", type=float, default=300)
    s.add_argument("--stop-file", type=Path, required=True)
    g = sub.add_parser("get", help="Download a repo folder if present; exit 1 if absent")
    u = sub.add_parser("put", help="Upload a local file or folder")
    for q in (g, u):
        q.add_argument("--path", required=True, help="path in the repo")
        q.add_argument("--local", type=Path, required=True)
    sub.add_parser("whoami")
    args = p.parse_args()

    api = api_from_env()
    hub = Hub(api, args.repo, args.run)
    if args.cmd == "whoami":
        print(api.whoami()["name"])
    elif args.cmd == "check-lock":
        try:
            print("[hub] lock:", hub.check_lock(args.name, args.stale_minutes))
        except LockError as exc:
            sys.exit(f"[hub] {exc}")
    elif args.cmd == "acquire":
        api.create_repo(args.repo, private=True, exist_ok=True)
        try:
            lock = hub.acquire(args.name, args.stale_minutes, args.takeover_stale)
        except LockError as exc:
            sys.exit(f"[hub] {exc}")
        args.session_file.write_text(lock["session"])
        print(f"[hub] {args.name} holds the {args.run} lock")
    elif args.cmd == "release":
        hub.release(args.session_file.read_text().strip())
    elif args.cmd == "pull":
        step = hub.pull(args.ckpt, args.run_dir)
        print(f"[hub] resume step: {step or 0}")
    elif args.cmd == "sync":
        sync_loop(hub, args.ckpt, args.run_dir, args.session_file.read_text().strip(),
                  args.interval, args.stop_file)
    elif args.cmd == "get":
        from huggingface_hub import snapshot_download
        if not hub.files(args.path.rstrip("/")):
            sys.exit(1)
        tmp = args.local.parent / ".hub-get"
        snapshot_download(args.repo, local_dir=tmp, allow_patterns=[args.path, f"{args.path}/**"],
                          token=api.token)
        args.local.parent.mkdir(parents=True, exist_ok=True)
        if args.local.exists():
            shutil.rmtree(args.local) if args.local.is_dir() else args.local.unlink()
        shutil.move(str(tmp / args.path), args.local)
        shutil.rmtree(tmp, ignore_errors=True)
    elif args.cmd == "put":
        api.create_repo(args.repo, private=True, exist_ok=True)
        if args.local.is_dir():
            # Skip generated model cards: PEFT's names a local base_model path, which HF rejects.
            api.upload_folder(repo_id=args.repo, folder_path=str(args.local), path_in_repo=args.path,
                              commit_message=f"Upload {args.path}", ignore_patterns=["README.md"])
        else:
            api.upload_file(path_or_fileobj=str(args.local), path_in_repo=args.path,
                            repo_id=args.repo, commit_message=f"Upload {args.path}")


if __name__ == "__main__":
    main()
