#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Precompute reach-verified placements and independent coverage ceilings for v2."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main() -> int:
    import infofield_v2_harness as h

    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="i10,i7,i5")
    ap.add_argument("--ceilings", action="store_true")
    ap.add_argument("--ceil-arms", default="i10")
    ap.add_argument("--ceil-regimes", default="nominal,spatial,stress")
    args = ap.parse_args()

    allp = h.DEV_PARTS + h.HOLDOUT_PARTS
    arms = tuple(a for a in args.arms.split(",") if a)
    t0 = time.perf_counter()
    pl = h.ensure_placements(allp, arms, workers=20)
    print(f"Placements ready ({time.perf_counter() - t0:.1f}s)")
    for p in allp:
        row = f"{p:15s}"
        for a in ("i10", "i7", "i5"):
            if f"{p}@{a}" in pl:
                d = pl[f"{p}@{a}"]
                row += f" | {a}: px={d['place_mm'][0]:.0f} reach={d['reachable_view_samples']:2d}/36"
        print(row, flush=True)

    if args.ceilings:
        c_arms = tuple(a for a in args.ceil_arms.split(",") if a)
        c_regs = tuple(r for r in args.ceil_regimes.split(",") if r)
        tc = time.perf_counter()
        data = h.ensure_ceilings(allp, c_arms, c_regs, workers=12)
        print(f"Ceilings ready: {len(data)} entries ({time.perf_counter() - tc:.1f}s)")
        for p in allp:
            for a in c_arms:
                vals = []
                for r in c_regs:
                    e = data.get(f"{p}@{a}@{r}")
                    if e:
                        vals.append(f"{r}: pool={e['executable_pool_size']} gc={e['geom_ceiling']:.3f} fc={e['feature_geom_ceiling']:.3f}")
                if vals:
                    print(f"{p:15s}@{a}: " + " | ".join(vals), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
