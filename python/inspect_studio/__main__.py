# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``python -m inspect_studio`` entry point.

Forwards to :func:`inspect_studio.cli.main` and propagates its exit code, so the
documented invocation

    python -m inspect_studio run --config configs/cell.json --out results/

behaves exactly like the ``inspect-studio`` console script declared in
``pyproject.toml``. ``python -m inspect_studio.cli`` keeps working as well.
"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
