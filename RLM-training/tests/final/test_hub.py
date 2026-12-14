"""HF handoff logic against an in-memory fake of HfApi (no network)."""

import importlib.util
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

HAVE_HUB = importlib.util.find_spec("huggingface_hub") is not None


class Conflict(Exception):
    response = SimpleNamespace(status_code=412)


class FakeApi:
    token = "t"

    def __init__(self):
        self.files, self.head, self.log = {}, 0, []

    def repo_info(self, repo):
        return SimpleNamespace(sha=str(self.head))

    def list_repo_files(self, repo):
        return sorted(self.files)

    def create_commit(self, repo, operations, commit_message, parent_commit=None):
        if parent_commit is not None and parent_commit != str(self.head):
            raise Conflict()
        for op in operations:
            if hasattr(op, "path_or_fileobj"):
                src = op.path_or_fileobj
                self.files[op.path_in_repo] = src if isinstance(src, bytes) else Path(src).read_bytes()
            else:
                self.files = {k: v for k, v in self.files.items() if not k.startswith(op.path_in_repo)}
        self.head += 1
        self.log.append(commit_message)

    def upload_folder(self, repo_id, folder_path, path_in_repo, commit_message):
        for f in Path(folder_path).rglob("*"):
            if f.is_file():
                self.files[f"{path_in_repo}/{f.relative_to(folder_path)}"] = f.read_bytes()
        self.head += 1
        self.log.append(commit_message)


def make_hub(api):
    from rlm_training.final.hub import Hub

    class TestHub(Hub):
        def read_text(self, path):
            data = self.api.files.get(path)
            return data.decode() if data is not None else None
    return TestHub(api, "team/repo", "final")


def old(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")


@unittest.skipUnless(HAVE_HUB, "needs huggingface_hub")
class LockTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi()
        self.hub = make_hub(self.api)

    def put_lock(self, name, minutes_ago, **extra):
        self.api.files["runs/final/LOCK.json"] = json.dumps(
            {"name": name, "session": "x", "start": old(60), "heartbeat": old(minutes_ago), **extra}).encode()

    def test_free_lock_is_taken(self):
        from rlm_training.final.hub import LockError
        lock = self.hub.acquire("ada", 20, False)
        self.assertTrue(self.hub.owns(lock["session"]))
        with self.assertRaises(LockError):
            make_hub(self.api).acquire("bob", 20, True)  # fresh heartbeat: never taken over

    def test_stale_lock_needs_the_flag(self):
        from rlm_training.final.hub import LockError
        self.put_lock("bob", 45)
        with self.assertRaisesRegex(LockError, "TAKEOVER_STALE_LOCK"):
            self.hub.acquire("ada", 20, False)
        lock = self.hub.acquire("ada", 20, True)
        self.assertEqual(lock["took_over_from"], "bob")

    def test_released_lock_is_free(self):
        self.put_lock("bob", 1, released=old(1))
        self.assertEqual(self.hub.check_lock("ada", 20), "free")

    def test_check_lock_only_blocks_someone_else(self):
        from rlm_training.final.hub import LockError
        self.put_lock("bob", 2)
        with self.assertRaisesRegex(LockError, "bob is training"):
            self.hub.check_lock("ada", 20)
        self.assertIn("previous session", self.hub.check_lock("bob", 20))

    def test_losing_the_commit_race_fails(self):
        from rlm_training.final.hub import LockError
        real = self.api.repo_info
        self.api.repo_info = lambda repo: SimpleNamespace(sha=str(int(real(repo).sha) - 1))
        with self.assertRaisesRegex(LockError, "retry"):
            self.hub.acquire("ada", 20, False)


@unittest.skipUnless(HAVE_HUB, "needs huggingface_hub")
class SyncTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi()
        self.hub = make_hub(self.api)
        self.tmp = Path(tempfile.mkdtemp())
        self.ckpt, self.run = self.tmp / "checkpoints", self.tmp / "run"

    def save(self, step):
        folder = self.ckpt / f"global_step_{step}"
        (folder / "policy").mkdir(parents=True)
        (folder / "policy/model.pt").write_bytes(b"w")
        (folder / "data.pt").write_bytes(b"d")
        (self.ckpt / "latest_ckpt_global_step.txt").write_text(str(step))

    def test_pointer_follows_the_folder_and_old_steps_are_pruned(self):
        for step in (25, 50, 75):
            self.save(step)
            self.hub.push_checkpoint(self.ckpt, step)
        self.assertEqual(self.hub.remote_step(), 75)
        folders = {f.split("/")[3] for f in self.api.files if "/checkpoints/" in f}
        self.assertEqual(folders, {"global_step_50", "global_step_75"})
        self.assertIn("data.pt", " ".join(self.api.files))
        i = self.api.log.index("final: checkpoint global_step_75")
        self.assertEqual(self.api.log[i + 1], "final: latest checkpoint is global_step_75")

    def test_sync_uploads_complete_checkpoint_logs_and_heartbeat(self):
        from rlm_training.final.hub import sync_loop
        session = self.hub.acquire("ada", 20, False)["session"]
        self.save(25)
        (self.run / "monitor").mkdir(parents=True)
        (self.run / "monitor/steps.jsonl").write_text('{"step": 1}\n')
        stop = self.tmp / "stop"
        stop.touch()  # one round, then exit
        sync_loop(self.hub, self.ckpt, self.run, session, 1, stop, sleep=lambda s: None)
        self.assertEqual(self.hub.remote_step(), 25)
        self.assertIn("runs/final/monitor/steps.jsonl", self.api.files)
        self.assertIn("heartbeat", json.loads(self.api.files["runs/final/LOCK.json"]))

    def test_sync_stops_when_the_lock_was_taken(self):
        from rlm_training.final.hub import sync_loop
        self.hub.acquire("ada", 20, False)
        stop = self.tmp / "stop"
        sync_loop(self.hub, self.ckpt, self.run, "someone-else", 1, stop, sleep=lambda s: None)
        self.assertTrue((self.run / "LOST_LOCK").exists())


if __name__ == "__main__":
    unittest.main()
