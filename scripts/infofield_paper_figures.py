#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate all figures and the graphical abstract for the MIF-ARM manuscript."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "python")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from infofield_paper_render import (  # noqa: E402
    BLUE, BLUE_DARK, INK, ORANGE, ORANGE_DARK, TEAL, TEAL_DARK, WHITE, Canvas, render_cell_3d,
)
import infofield_paper_figures_a as fa  # noqa: E402
import infofield_paper_figures_b as fb  # noqa: E402


def make_graphical_abstract(scene) -> None:
    cv = Canvas(2100, 1080, scale=2)
    import numpy as np
    from infofield_paper_render import render_cell_3d, BORDER, PANEL_BG
    Vw, T, arm, data = scene["Vw"], scene["T"], scene["arm"], scene["data"]
    pos = np.array(data["positions_mm"])
    axs = np.array(data["axes"])
    qs = np.array(data["q_list"])

    titles = [
        ("Measurement-aware field", TEAL, TEAL_DARK),
        ("Manifold-constrained planning", BLUE, BLUE_DARK),
        ("Active closed-loop scan", ORANGE, ORANGE_DARK),
    ]
    xs = [(30, 680), (725, 1375), (1420, 2070)]
    for (x0, x1), (ttl, tc, td) in zip(xs, titles):
        cv.box(x0, 40, x1, 900, fill=PANEL_BG, outline=td, width=3, radius=12)
        cv.box(x0, 40, x1, 112, fill=tc, radius=10)
        cv.text((x0 + x1) / 2, 76, ttl, size=30, bold=True, color=WHITE, anchor="mm")

    render_cell_3d(cv, (42, 124, 668, 580), arm=arm, q=qs[0], workpiece_V=Vw, workpiece_T=T,
                   view_positions=pos, view_axes=axs, frustum_indices=[0],
                   cam_eye=(-850, -1650, 1250), cam_target=(350, 0, 360), fov_deg=33.0, show_markers=False, workpiece_color="#8FB8D4")
    cv.text(355, 650, "J(x,a) = Σ T_u(x) · Φ(raw_u · q_u)", size=23, serif=True, italic=True, color=TEAL_DARK, anchor="mm")
    cv.text(355, 730, "Replaces geometry-only task field\nwith differentiable measurement response", size=24, color=INK, anchor="ma", align="center")

    render_cell_3d(cv, (737, 124, 1363, 580), arm=arm, q=qs[2], workpiece_V=Vw, workpiece_T=T,
                   view_positions=pos, view_axes=axs, frustum_indices=[0, 3, 6],
                   cam_eye=(-850, -1650, 1250), cam_target=(350, 0, 360), fov_deg=33.0, show_markers=False, workpiece_color="#8FB8D4")
    cv.text(1050, 650, "log J ascent on manifold + outer score S", size=25, bold=True, color=BLUE_DARK, anchor="mm")
    cv.text(1050, 730, "IK + limits + singularity + mesh/table\nclearance enforced in every view", size=24, color=INK, anchor="ma", align="center")

    render_cell_3d(cv, (1432, 124, 2058, 580), arm=arm, q=qs[-1], workpiece_V=Vw, workpiece_T=T,
                   view_positions=pos, view_axes=axs, frustum_indices=[len(pos) - 2, len(pos) - 1],
                   cam_eye=(-850, -1650, 1250), cam_target=(350, 0, 360), fov_deg=33.0, workpiece_color="#C9DCE8")
    cv.text(1745, 650, "Gaussian prior + belief update", size=25, bold=True, color=ORANGE_DARK, anchor="mm")
    cv.text(1745, 730, "Survival adapts to local reflectance;\n0 table / infeasible views across 240 runs", size=24, color=INK, anchor="ma", align="center")

    for xa, xb in ((685, 720), (1380, 1415)):
        cv.arrow(xa, 470, xb, 470, color=INK, width=6, head=18)

    cv.box(30, 935, 2070, 1050, fill=WHITE, outline=TEAL, width=3, radius=14)
    cv.text(1050, 992, "MIF-ARM: 28% less travel and 82% smoother paths than greedy NBV; 0 collision or table violations in 240 runs",
            size=27, bold=True, color=TEAL_DARK, anchor="mm")
    cv.save(fa.FIG / "graphical_abstract", dpi=600, pdf=True)
    print("Saved graphical_abstract")


def main() -> int:
    fa.FIG.mkdir(parents=True, exist_ok=True)
    scene = fa.get_flange_scene()
    fa.make_fig1(scene)
    fa.make_fig2(scene)
    fa.make_fig3(scene)
    make_graphical_abstract(scene)

    stats = json.loads((fa.DATA / "paper_stats.json").read_text(encoding="utf-8"))
    r20 = json.loads((fa.DATA / "rounds" / "round_20.json").read_text(encoding="utf-8"))
    fb.make_fig4(stats, r20["rows"])
    fb.make_fig5(stats)
    fb.make_fig6(stats, scene["data"])
    fb.make_fig7(stats)
    fb.make_fig8(stats, {})
    print("All figures generated ->", fa.FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
