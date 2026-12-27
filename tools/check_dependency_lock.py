from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ROOT / "requirements" / "constraints-py313-win-amd64.txt"
REQUIRED = {
    "cmake", "ninja", "scikit-build-core", "pybind11", "numpy", "scipy", "open3d",
    "urdf-parser-py", "cadquery-ocp-novtk", "dearpygui", "pillow", "pytest",
    "pyside6-essentials", "shiboken6", "qtpy", "pyqtribbon",
}


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> int:
    lines = CONSTRAINTS.read_text(encoding="utf-8").splitlines()
    entries = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^ ]+) ((?:--hash=sha256:[0-9a-f]{64})(?: +--hash=sha256:[0-9a-f]{64})*)$", line)
        if match is None:
            raise SystemExit(f"dependency lock entry lacks an exact pin/hash: {line}")
        entries[_normalise(match.group(1))] = line
    missing = REQUIRED - entries.keys()
    extra = entries.keys() - REQUIRED
    if missing or extra:
        raise SystemExit(f"dependency lock set mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    print(f"dependency lock verified: {len(entries)} exact entries with sha256 hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
