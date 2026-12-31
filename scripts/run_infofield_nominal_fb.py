#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nominal-reflectance counterpart for the 6x5 spatial-albedo feedback comparison.

Runs fb_obs and fb_hybrid on uniform rho (6 parts x 5 seeds) and combines them
with mif_default / mif_no_loop / mif_no_gs rows already computed in R20/R21 on the
identical (part, seed) grid, plus nbv from R20.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_infofield_bc_study as drv  # noqa: E402


def main() -> int:
    out_root = ROOT / "results" / "research" / "infofield_bc"
    parts6 = ["flange", "bracket", "plate", "demo_part", "link_1", "link_3"]
    seeds5 = [11, 23, 37, 51, 67]
    t0 = time.perf_counter()
    cache = {}
    new_rows = []
    for label, payload in (("fb_obs", {"feedback_source": "observed"}), ("fb_hybrid", {"feedback_source": "hybrid"})):
        for part in parts6:
            for sd in seeds5:
                new_rows.append(drv.run_single(part, label, "variant", payload, sd, 10, cache, rho_mode="uniform"))
            print(f"[nominal_fb] {label} {part} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    r20 = json.loads((out_root / "rounds" / "round_20.json").read_text(encoding="utf-8"))
    r21 = json.loads((out_root / "rounds" / "round_21.json").read_text(encoding="utf-8"))
    keep20 = [r for r in r20["rows"] if r["method"] in ("mif_default", "nbv", "visibility_cone")]
    keep21 = [r for r in r21["rows"] if r["method"] in ("mif_no_loop", "mif_no_gs", "mif_no_loop_no_gs")]
    all_rows = keep20 + keep21 + new_rows
    methods = sorted({r["method"] for r in all_rows})
    rec = {
        "kind": "nominal_fb", "rho_mode": "uniform", "parts": parts6, "seeds": seeds5,
        "total_s": round(time.perf_counter() - t0, 2),
        "summary": drv.aggregate(all_rows),
        "rows": all_rows, "methods": methods,
    }
    (out_root / "supp_nominal_fb.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[nominal_fb] all done in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
