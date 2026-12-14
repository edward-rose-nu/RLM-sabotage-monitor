"""Pack source + Zian's 1k set and upload it to the team's private HF repo.

The final-run notebook downloads this bundle, so teammates need only an HF token.
Run once per code change, from a clean checkout of the branch you want trained:
  HF_TOKEN=... python3 RLM-training/final/scripts/publish_final.py --repo ORG/rlm-monitor-final
Needs huggingface_hub (pip install huggingface_hub).
"""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parents[1]  # RLM-training/final
TRAINING_DIR = HERE.parent
ROOT = TRAINING_DIR.parent
ZIAN = ("src", "scripts", "configs", "tests", "pyproject.toml", "uv.lock", ".python-version", "README.md")
TRAINING = ("rlm_training", "scripts", "tests", "pyproject.toml", "README.md",
            "final/scripts", "final/colab/README.md", "final/README.md")

BUNDLE = "code/rlm-final-src.tar.gz"
DATA = ("datasets/mrt-monitor-1000.zip", "datasets/README.md",
        "datasets/tool-demos")  # RLM warm-start demonstrations (TOOL_DEMOS), when present


def sources(entry: Path):
    for path in sorted(entry.rglob("*")) if entry.is_dir() else [entry]:
        if (path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
                and path.suffix not in {".pyc", ".pyo"}):
            yield path


def build(destination: Path) -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    info = {"commit": commit, "uncommitted_changes": dirty}
    with tarfile.open(destination, "w:gz") as archive:
        for base, names in ((ROOT, ZIAN + DATA), (TRAINING_DIR, TRAINING)):
            for name in names:
                for path in sources(base / name):
                    archive.add(path, arcname=f"RLM-monitor/{path.relative_to(ROOT)}", recursive=False)
        blob = json.dumps(info).encode()
        entry = tarfile.TarInfo("RLM-monitor/RLM-training/final/SOURCE.json")
        entry.size = len(blob)
        archive.addfile(entry, io.BytesIO(blob))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="private HF model repo, e.g. ORG/rlm-monitor-final")
    args = p.parse_args()
    destination = HERE / "colab" / "rlm-final-src.tar.gz"
    info = build(destination)
    if info["uncommitted_changes"]:
        print("WARNING: uncommitted changes are included; commit first so runs are traceable")
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(destination), path_in_repo=BUNDLE, repo_id=args.repo,
                    commit_message=f"Code bundle at {info['commit'][:10]}")
    print(f"Uploaded {destination.stat().st_size:,} bytes to {args.repo}/{BUNDLE} "
          f"(commit {info['commit'][:10]})")


if __name__ == "__main__":
    main()
