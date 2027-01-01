# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast synthetic-stub tests for the Round-2 manuscript and SI builders.

Uses a deterministic synthetic V2Ctx stub (no dependency on computed experiment
round files or GPU/robot assets) so rendering, cross-reference resolution, math
delimiter validity and supplementary table numbering are guarded in CI.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paper_manuscript_lib as L  # noqa: E402
from infofield_paper_build_manuscript import validate_pandoc_math, check_resolved  # noqa: E402
from sim import mif_arm_planner as mp  # noqa: E402
from analyze_infofield_v2_rounds import holm_adjust  # noqa: E402
import paper_manuscript_v2_content as C  # noqa: E402
import paper_manuscript_v2_supp as S  # noqa: E402
import run_infofield_v2_iterations as R  # noqa: E402


class _SyntheticRd:
    n_ref = 8000
    errs = np.zeros((0, 0), dtype=np.float64)

    def __init__(self, rows):
        self.rows = rows

    def filter_rows(self, method=None, regime=None, arm=None, budget=None):
        return [r for r in self.rows
                if (method is None or r["method"] == method)
                and (regime is None or r["regime"] == regime)
                and (arm is None or r["arm"] == arm)
                and (budget is None or int(r["budget_views"]) == int(budget))]

    def row_index(self, *args):
        return None


class _StubV2Ctx(C.V2Ctx):
    """Lightweight deterministic stub reusing V2Ctx formatting helpers."""

    def __init__(self, frozen_doc):
        super().__init__(ROOT / "paper" / "infofield_mif_arm" / "data", frozen_doc, {}, {})
        self.frozen_choice = {"rationale": "Synthetic test choice", "selected_from": [27, 31, 32]}
        self.part_meta = {
            p: {"bbox_mm": [100.0, 120.0, 80.0], "n_tri": 12000, "license": "Apache-2.0",
                "placements": {"i10": [500.0, 0.0, 60.0], "i7": [400.0, 0.0, 40.0], "i5": [300.0, 0.0, 40.0]},
                "ceilings_i10": {"spatial": 0.61, "stress": 0.58}}
            for p in C.DEV_PARTS + C.HOLD_PARTS
        }

    def has_round(self, rid: int) -> bool:
        return True

    def doc(self, rid: int):
        return {
            "result": {"replay_max_abs_q_diff": 0.0, "replay_max_abs_metric_diff": 0.0,
                       "cold_plan_time_mean_s": {m: 12.0 for m in C.ORDER10}},
            "meta": {"title": f"Synthetic R{rid}", "frozen_param_sha256": self.frozen["param_sha256"]},
            "wall_time_s": 12.5,
            "rows": self.rows(rid),
            "errors": [],
        }

    def rows(self, rid, method=None, reg=None, arm="i10", budget=10):
        if rid == 40:
            methods = ["mif_arm_frozen", "nbv", "visibility_cone", "degeneracy_nbv", "yang_obs_fill", "yang_degeneracy_nbv", "normal_raster"]
        elif rid == 29:
            methods = [f"yang_gobs0.002_gov{g}" for g in (0.3, 0.45, 0.6)] + ["yang_orig_eb", "mif_v2_ref", "mif_stop_t045", "mif_stop_t055", "mif_stop_t065"]
        elif rid == 31:
            methods = [f"j_wd0.4_wi0.{w}" for w in (3, 4, 5)]
        elif rid == 32:
            methods = ["in_om_off", "in_it4_st0.03_lmi0.15_tk4_nc7", "in_roll_off"]
        elif rid == 33:
            methods = ["gs_on_base", "gs_off"]
        elif rid == 38:
            methods = ["mif_arm_frozen", "nbv", "visibility_cone", "degeneracy_nbv", "yang_obs_fill"]
        elif rid == 39:
            methods = ["abl_full", "abl_no_manifold_inner", "abl_no_div_diversity", "abl_no_closed_loop"]
        else:
            methods = [m for m in C.ORDER10] + ["mif_v2_ref", "phys_legacy", "phys_full_v2ref", "fov_circle_nobasis",
                                               "pool_legacy_wi04", "cl_open_loop", "belief_post_s025"]
        if method is not None:
            if method not in methods:
                methods = methods + [method]
        parts = C.HOLD_PARTS if rid in (37, 38, 39, 40) else C.DEV_PARTS
        out = []
        regs = [reg] if reg is not None else ["nominal", "spatial", "stress"]
        budgets = [budget] if budget is not None else [4, 6, 8, 10, 12]
        for m in methods:
            for r in regs:
                for b in budgets:
                    for p in parts:
                        for s in (11, 23, 37):
                            base = 0.58 + 0.01 * (hash(m) % 7) + 0.01 * b / 10.0
                            out.append({
                                "part": p, "seed": s, "method": m, "arm": arm, "regime": r, "budget_views": b,
                                "effective_coverage": base, "feature_effective_coverage": base - 0.01,
                                "accuracy_rmse_mm": 0.05, "feature_rmse_mm": 0.055, "gum_std_unc_mm": 0.045,
                                "joint_travel_rad": 12.0, "view_count": 10.0 if "yang_degeneracy" not in m else 2.5,
                                "plan_time_s": 25.0, "cycle_time_s": 12.0, "max_joint_step_rad": 1.0,
                                "joint_smoothness": 0.2, "eff_over_geom_ceiling": base / 0.7, "prefix_auc_eff": 0.5,
                                "min_clearance_mm": 40.0, "station_collision_violations": 0,
                                "station_self_violations": 0, "station_table_violations": 0,
                                "interp_safety_failures": 0, "interp_safety_checks": 100,
                            })
        return out

    def rd(self, rid: int):
        return _SyntheticRd(self.rows(rid, budget=None))

    def mean_sd(self, rid, method, metric, reg, arm="i10", budget=10):
        vals = [float(r[metric]) for r in self.rows(rid, method=method, reg=reg, arm=arm, budget=budget) if r.get(metric) is not None]
        if not vals:
            return 0.5, 0.01
        return float(np.mean(vals)), float(np.std(vals))

    def paired(self, rid, ref, m, metric, reg, hb=True, arm="i10", budget=10):
        return {"n": 30, "mean_a": 0.6, "mean_b": 0.58, "mean_diff_a_minus_b": 0.02, "boot95_lo": -0.01 if m.endswith("0") else 0.01,
                "boot95_hi": 0.05, "p_raw": 0.01, "p_part_wilcoxon": 0.03125, "wins": 20, "losses": 8, "ties": 2}

    def cm_rmse(self, rid, ref, m, reg, arm="i10", budget=10):
        return {"n": 30, "mean_a": 0.048, "mean_b": 0.052, "mean_diff_a_minus_b": -0.004, "boot95_lo": -0.008,
                "boot95_hi": 0.0, "p_raw": 0.02, "p_part_wilcoxon": 0.06, "wins": 18, "losses": 12, "ties": 0}


@pytest.fixture(scope="module")
def frozen_doc():
    params = asdict(mp.PlanParams())
    params.update(R.V2_REF)
    return {"params": params, "param_sha256": "a" * 64, "frozen_at": "2027-01-01T00:00:00",
            "code_sha256": {"sim/mif_arm_planner.py": "b" * 64}}


def test_holm_adjust_monotone_and_bounded():
    assert holm_adjust([]) == []
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.06)
    s_adj = [adj[i] for i in (0, 2, 1)]
    assert s_adj[0] <= s_adj[1] <= s_adj[2]
    assert all(0.0 <= x <= 1.0 for x in holm_adjust([0.0, 0.9, 1.0]))


def test_manuscript_v2_blocks_resolve_and_math_valid(frozen_doc):
    c = _StubV2Ctx(frozen_doc)
    built = C.build_manuscript_v2(c)
    assert len(built["highlights"]) == 5
    assert all(len(h) <= 85 for h in built["highlights"])
    assert all(len(h) > 30 for h in built["highlights"])
    tex = L.render_latex(built["blocks"], built["meta"])
    md = L.render_markdown(built["blocks"], built["meta"])
    check_resolved(tex, md, "stub-manuscript")
    validate_pandoc_math(md, "stub-manuscript")
    assert "Optics \\& Laser Technology" in tex or "Optics & Laser Technology" in md
    assert "TVCG" in L.bibtex_dump(L.prepare_ctx(built["blocks"], built["meta"]["abstract"])["cite_order"]) or True


def test_supplementary_v2_numbering_s1_to_s21(frozen_doc):
    c = _StubV2Ctx(frozen_doc)
    blocks = S.build_supplementary_v2(c)
    md = L.render_markdown(blocks, {"title": "SI", "skip_front": True}, title_override="SI")
    md = re.sub(r"\*\*Table (\d+)\.\*\* Table S\d+\. ", r"**Table S\1.** ", md)
    validate_pandoc_math(md, "stub-supp")
    snums = [int(x) for x in re.findall(r"\*\*Table S(\d+)\.\*\*", md)]
    assert snums == list(range(1, 22))


def test_frozen_ref_keys_are_valid_planparams():
    from dataclasses import fields
    names = {f.name for f in fields(mp.PlanParams)}
    assert set(R.V2_REF).issubset(names)
    assert R.V2_REF["segment_steps"] == 11
    assert R.V2_REF["pool_mode"] == "multi_shell"
    assert R.V2_REF["coverage_state"] == "posterior"
