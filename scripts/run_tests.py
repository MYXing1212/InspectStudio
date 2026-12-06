#!/usr/bin/env python
"""Run the test suite in a plugin-isolated environment.

A machine with ROS installed registers ``launch_pytest`` globally; its autoload
once aborted collection because ``lark`` was missing, and any other globally
installed plugin can change collection order or add markers the project does
not expect.  This runner is the reproducible entry point:

* ``PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`` -- only pytest's built-in plugins load;
* ``PYTHONPATH=<repo>/python`` -- ``inspect_studio`` resolves without relying
  on an editable install leaking into the caller's environment.

Usage::

    python scripts/run_tests.py            # whole suite
    python scripts/run_tests.py tests/test_t17_studio_layout.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    python_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root / "python"), python_path) if part
    )
    command = [sys.executable, "-m", "pytest", *argv]
    return subprocess.call(command, cwd=str(root), env=env)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
