#!/usr/bin/env python3
"""Mechanically check the license evidence ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "license-evidence.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true", help="fail on incomplete evidence")
    args = parser.parse_args()
    try:
        data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"license evidence unreadable: {exc}", file=sys.stderr)
        return 2
    problems = []
    for item in data.get("direct_dependencies", []):
        if item.get("status") in {"unknown", "red", "pending"}:
            problems.append(f"direct dependency: {item.get('name')}")
    for section in ("occt", "cuda", "internal_assets"):
        status = data.get(section, {}).get("status")
        if status in {"unknown", "red", "pending"}:
            problems.append(f"{section}: {status}")
    if args.release and problems:
        print("RELEASE BLOCKED: " + "; ".join(problems), file=sys.stderr)
        return 1
    print("license evidence: " + ("blocked" if problems else "complete"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
