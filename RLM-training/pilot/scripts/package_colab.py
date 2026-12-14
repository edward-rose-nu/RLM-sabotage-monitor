"""Pack source + Dylan's pilot files into RLM-training/pilot/colab/ for Colab.

No models, checkpoints, outputs or Git data.
Usage: python3 RLM-training/pilot/scripts/package_colab.py [--pilot ../pilot-ds-flash-v3]
"""
import argparse
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parents[1]  # RLM-training/pilot
TRAINING_DIR = HERE.parent
ROOT = TRAINING_DIR.parent
ZIAN = ("src", "scripts", "configs", "tests", "pyproject.toml", "uv.lock",
        ".python-version", "README.md")  # same list as scripts/package_colab.py
TRAINING = ("rlm_training", "scripts", "tests", "pyproject.toml", "README.md",
            "pilot/scripts", "pilot/configs", "pilot/README.md")
PILOT_FILES = ("selection.jsonl", "candidates.jsonl")


def sources(entry: Path):
    for path in sorted(entry.rglob("*")) if entry.is_dir() else [entry]:
        if (path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
                and path.suffix not in {".pyc", ".pyo"}):
            yield path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=HERE / "data/pilot-ds-flash-v3",
                   help="Folder with Dylan's selection.jsonl and candidates.jsonl")
    args = p.parse_args()
    missing = [n for n in PILOT_FILES if not (args.pilot / n).is_file()]
    if missing:
        raise SystemExit(f"Missing {missing} in {args.pilot}; pass --pilot <Dylan's folder>")
    destination = HERE / "colab/rlm-pilot-colab.tar.gz"
    destination.parent.mkdir(exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for base, names in ((ROOT, ZIAN), (TRAINING_DIR, TRAINING)):
            for name in names:
                for path in sources(base / name):
                    archive.add(path, arcname=f"RLM-monitor/{path.relative_to(ROOT)}",
                                recursive=False)
        for name in PILOT_FILES:
            archive.add(args.pilot / name, recursive=False,
                        arcname=f"RLM-monitor/RLM-training/pilot/data/pilot-ds-flash-v3/{name}")
    print(destination)
    print(f"{destination.stat().st_size:,} bytes; see RLM-training/pilot/colab/README.md")


if __name__ == "__main__":
    main()
