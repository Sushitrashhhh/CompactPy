"""Zip the current working tree (including uncommitted changes) for upload to a Colab runtime.

Usage:  python bin/make_colab_zip.py      ->  dist/compactpy-src.zip
Then upload the zip to /content on the Colab runtime and run notebooks/compactpy_gpu_tests.ipynb
with SOURCE = "zip".
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "compactpy-src.zip"
INCLUDE = ["compactpy", "tests", "bin", "notebooks", "pyproject.toml", "setup.py", "README.md", "LICENSE"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in INCLUDE:
            path = ROOT / name
            files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
            for f in files:
                if SKIP_PARTS.intersection(f.relative_to(ROOT).parts):
                    continue
                zf.write(f, f.relative_to(ROOT).as_posix())
                count += 1
    print(f"wrote {OUT} ({count} files, {OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
