"""Build a source-only upload for a Colab runtime without GitHub credentials."""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("src", "scripts", "configs", "tests", "pyproject.toml", "uv.lock",
           ".python-version", "README.md")


def main():
    destination = ROOT / "outputs/rlm-colab-source.tar.gz"
    destination.parent.mkdir(exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for name in INCLUDE:
            entry = ROOT / name
            paths = sorted(entry.rglob("*")) if entry.is_dir() else [entry]
            for path in paths:
                if (path.is_file() and not path.is_symlink()
                        and "__pycache__" not in path.parts
                        and path.suffix not in {".pyc", ".pyo"}):
                    archive.add(path, arcname=f"RLM-monitor/{path.relative_to(ROOT)}",
                                recursive=False)
    print(destination)
    print(f"{destination.stat().st_size:,} bytes; source only, no data/models/credentials")


if __name__ == "__main__":
    main()
