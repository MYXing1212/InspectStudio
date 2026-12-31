#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the submission package for MIF-ARM (OLT target).

Outputs (under paper/infofield_mif_arm/):
  manuscript/paper.tex          -- Elsevier elsarticle LaTeX source
  manuscript/refs.bib           -- BibTeX database (only cited keys, verified entries)
  manuscript/manuscript.md      -- Pandoc Markdown source (same block model & citation order)
  manuscript/MIF_ARM_Manuscript.docx -- Pandoc DOCX with polished A4 typography & embedded figures
  manuscript/highlights.txt     -- <=85-character highlights file
  manuscript/cover_letter.md    -- Cover letter draft
  supplementary/Supplementary_Information.{md,tex,docx} -- Frozen parameters, extended tables, tests
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper_manuscript_lib as L  # noqa: E402
from paper_manuscript_content import build_all  # noqa: E402

PAPER = ROOT / "paper" / "infofield_mif_arm"
DATA = PAPER / "data"
FIGDIR = PAPER / "figures"
MDIR = PAPER / "manuscript"
SDIR = PAPER / "supplementary"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def build_supplementary(data, extra, frozen) -> list[dict]:
    B = []
    B.append(L.P("This supplementary document accompanies the manuscript *" +
                 "Measurement-aware information fields on the robot kinematic manifold: closed-loop viewpoint planning for structured-light 3D measurement*. "
                 "All values are generated programmatically from `paper_stats.json`, `frozen_params.json`, `paper_extra_facts.json` and the raw round JSON files so that they match the main text exactly."))
    B.append(L.H(1, "Frozen parameter tables"))

    def param_table(key: str, title: str, caption: str, descriptions: dict[str, str]):
        vals = frozen[key]
        rows = [[f"`{k}`", f"{v}" if v is not None else "None (set per cell)", descriptions.get(k, "Frozen model/planner parameter")]
                for k, v in sorted(vals.items())]
        return L.TAB(f"{title}", caption, ["Parameter", "Frozen value", "Role"], rows, align="lll")

    pp_desc = {
        "field_mode": "Measurement quality modulation enabled (`task_only` for ablation)",
        "optimize_on_manifold": "Enable inner joint-space refinement",
        "closed_loop": "Enable coverage/relevance belief updates",
        "feedback_source": "Source of field-relevance coverage belief (`model`, `observed`, `hybrid`)",
        "obs_feedback_gain": "Survival gain in observed coverage update O",
        "use_gs_prior": "Use flattened Gaussian point-density prior",
        "w_cov": "Weight of precision-weighted effective gain in outer score",
        "w_info": "Weight of normalised log field value in outer score",
        "lambda_move": "Outer squared-travel penalty weight",
        "lambda_smooth": "Outer squared second-difference penalty weight",
        "lambda_move_inner": "Inner tether weight to previous configuration",
        "prec_weight": "Precision weight blend factor p_w",
        "travel_ref_rad2": "Outer travel normalising reference (rad^2)",
        "smooth_ref_rad2": "Outer roughness normalising reference (rad^2)",
        "cov_gamma": "Coverage decay exponent in relevance update",
        "gs_gamma": "Gaussian confidence exponent in relevance update",
        "gs_bandwidth_mm": "In-plane bandwidth of Gaussian prior kernels (mm)",
        "gs_max_points": "Maximum measured points retained for Gaussian prior",
        "max_views": "Maximum number of executed views K_max",
        "stop_at_target": "Enable model-belief early stopping",
        "target_eff_cov": "Internal effective coverage early-stop target",
        "coarse_pool": "Shortlist primary top-J count",
        "refine_top_k": "Number of Stage-1 candidates refined on manifold",
        "inner_iters": "Maximum accepted inner log-J ascent steps",
        "inner_step_rad": "Normalised inner step length in joint space (rad)",
        "inner_mode": "`path` (checkpoint selection) vs `j_only`",
        "inner_checkpoints": "Maximum checkpoints subsampled along trace",
        "standoff_mm": "Nominal sensor-to-target standoff distance (mm)",
        "joint_margin_rad": "Joint-limit clamping margin (rad)",
        "cand_mode": "`legacy` broad pool composition",
    }
    B.append(param_table("PlanParams", "sp1", "Table S1. Frozen `PlanParams` configuration of MIF-ARM.", pp_desc))
    B.append(param_table("MeasFieldParams", "sp2", "Table S2. Frozen `MeasFieldParams` of the measurement-aware information field.", {}))
    B.append(param_table("MetrologyConfig", "sp3", "Table S3. Frozen `MetrologyConfig` of the independent evaluator (`table_z_mm` is set to 60 for i10 and 40 for i5/i7).", {}))

    B.append(L.H(1, "Extended benchmark tables"))
    mo = data["main"]["overall"]
    morder = ["mif_default", "nbv", "degeneracy_nbv", "visibility_cone", "feature_fmq", "gain_frontier", "gs_nbv", "normal_raster"]
    mnames = {
        "mif_default": "MIF-ARM", "nbv": "Greedy NBV", "degeneracy_nbv": "Degeneracy-NBV",
        "visibility_cone": "Vis.-cone", "feature_fmq": "FMQ feature", "gain_frontier": "Gain-frontier",
        "gs_nbv": "GS-NBV", "normal_raster": "Normal raster",
    }
    rows = []
    for m in morder:
        o = mo[m]
        rows.append([
            mnames[m],
            f"${o['accuracy_mae_mm']['mean']:.4f} \\pm {o['accuracy_mae_mm']['sd']:.4f}$",
            f"${o['p95_error_mm']['mean']:.4f} \\pm {o['p95_error_mm']['sd']:.4f}$",
            f"${o['max_joint_step_rad']['mean']:.3f} \\pm {o['max_joint_step_rad']['sd']:.3f}$",
            f"${o['cycle_time_s']['mean']:.2f} \\pm {o['cycle_time_s']['sd']:.2f}$",
            f"${o['plan_time_s']['mean']:.2f} \\pm {o['plan_time_s']['sd']:.2f}$",
            f"{o['min_clearance_mm']['mean']:.1f}",
            f"{o['min_table_clearance_mm']['mean']:.2f}",
        ])
    B.append(L.TAB("sp4", "Table S4. Extended main-benchmark metrics (mean $\\pm$ SD where applicable) on 30 paired runs.",
                   ["Method", "MAE (mm)", "P95 (mm)", "Max step (rad)", "Cycle (s)", "Plan (s)", "Mean min. clr. (mm)", "Mean min. tbl. clr. (mm)"],
                   rows, align="lccccccc"))

    bp = data["main"]["by_part"]
    parts = ["flange", "bracket", "plate", "demo_part", "link_1", "link_3"]
    part_labels = ["Flange", "Bracket", "Plate", "Demo", "Link 1", "Link 3"]
    prows = []
    for m in morder:
        prows.append([mnames[m]] + [f"{bp[m][p]['effective_coverage']:.4f}" for p in parts])
    B.append(L.TAB("sp5", "Table S5. Per-workpiece mean effective coverage across all eight methods (5 draw seeds per cell).",
                   ["Method"] + part_labels, prows, align="lcccccc"))
    frows = []
    for m in morder:
        frows.append([mnames[m]] + [f"{bp[m][p]['feature_effective_coverage']:.4f}" for p in parts])
    B.append(L.TAB("sp5b", "Table S6. Per-workpiece mean feature effective coverage across all eight methods.",
                   ["Method"] + part_labels, frows, align="lcccccc"))

    ao = data["ablation"]["overall"]
    arows = []
    for m in ao:
        arows.append([
            m, f"${ao[m]['view_count']['mean']:.2f} \\pm {ao[m]['view_count']['sd']:.2f}$",
            f"{ao[m]['accuracy_mae_mm']['mean']:.4f}", f"{ao[m]['p95_error_mm']['mean']:.4f}",
            f"{ao[m]['max_joint_step_rad']['mean']:.3f}",
            f"${ao[m]['cycle_time_s']['mean']:.2f} \\pm {ao[m]['cycle_time_s']['sd']:.2f}$",
            f"${ao[m]['plan_time_s']['mean']:.2f} \\pm {ao[m]['plan_time_s']['sd']:.2f}$",
        ])
    B.append(L.TAB("sp7", "Table S7. Extended ablation and counterfactual metrics from Round 21.",
                   ["Variant", "Views", "MAE (mm)", "P95 (mm)", "Max step (rad)", "Cycle (s)", "Plan (s)"],
                   arows, align="lcccccc"))

    B.append(L.H(1, "Unit tests, determinism and reproduction"))
    B.append(L.P("Two pytest modules guard the implementation (`24 passed` at submission preparation):"))
    B.append(L.ITEMS([
        "`tests/test_infofield_bc.py` (12 tests): analytic MIF position/axis gradients vs. central finite differences; tangent gradient orthogonality to unit axis; `task_only` invariance to steepness parameters and relative equivalence with upstream `value_and_gradient` to 1e-8; FK sensor position and Jacobian finite-difference checks; below-table pose rejection; IK cold-start determinism; strict top-25% feature mask; below-table camera geometric unmeasurability; nominal reflectance prior separation from true dark-patch reflectance; GUM inverse-variance fusion weights and finite metrics.",
        "`tests/test_t72_infofield3d.py` (12 tests): upstream InfoField3D field construction, Gaussian unit scene build, analytic value/gradient regression, planner smoke-test determinism, executed-pose feasibility and table-clearance invariants, Gaussian prior confidence field behaviour and exact zeroing when `use_gs_prior=False`.",
    ]))
    B.append(L.P("Cross-process determinism check: comparing Round 20 and the independent Round 21 rerun for "
                 "`mif_default` across the same 30 `(part, seed)` keys, maximum absolute differences are "
                 "`effective_coverage=0`, `feature_effective_coverage=0`, `coverage=0`, `accuracy_rmse_mm=0`, "
                 "`accuracy_mae_mm=0`, `p95_error_mm=0`, `joint_travel_rad=0`, `joint_smoothness=0`, "
                 "`max_joint_step_rad=0`, `cycle_time_s=0` and `view_count=0` (wall-clock `plan_time_s` "
                 "excluded from determinism checks because it depends on host scheduling load)."))
    B.append(L.P("Full reproduction commands, script locations and data provenance are documented in "
                 "`paper/infofield_mif_arm/README_REPRODUCE.md`."))
    return B



def validate_pandoc_math(md_text: str, label: str):
    """Simulate Pandoc's tex_math_dollars inline rule and assert no stray single $ remains."""
    D = "$"
    problems = []
    for ln_no, line in enumerate(md_text.splitlines(), 1):
        # strip backtick code spans (none contain $ in our doc, but be safe)
        line_clean = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)
        i = 0
        n = len(line_clean)
        while i < n:
            if line_clean[i] == D:
                # skip display math $$ on single line or $$ blocks
                if i + 1 < n and line_clean[i + 1] == D:
                    # find closing $$
                    j = line_clean.find(D + D, i + 2)
                    if j != -1:
                        i = j + 2
                        continue
                    # multi-line $$ block: ignore on this line
                    i += 2
                    continue
                # opening single $: next char non-space and not $
                if i + 1 < n and not line_clean[i + 1].isspace() and line_clean[i + 1] != D:
                    # find valid closing $
                    j = i + 1
                    found = -1
                    while j < n:
                        if line_clean[j] == D:
                            prev_ok = not line_clean[j - 1].isspace() and line_clean[j - 1] != D
                            next_ch = line_clean[j + 1] if j + 1 < n else " "
                            if prev_ok and not next_ch.isdigit() and next_ch != D:
                                found = j
                                break
                            if next_ch == D:
                                break
                        j += 1
                    if found != -1:
                        i = found + 1
                        continue
                problems.append((ln_no, line_clean[max(0, i - 40):i + 40]))
            i += 1
    if problems:
        for p in problems[:15]:
            print(f"UNMATCHED $ in {label} line {p[0]}: {p[1]}")
        raise AssertionError(f"{label}: {len(problems)} unmatched single $ delimiters")


def check_resolved(tex: str, md: str, label: str):
    for name, txt in [("tex", tex), ("md", md)]:
        import re as _re
        cleaned = _re.sub(r"\\(?:ref|label|eqref|cite)\{[^}]*\}", "", txt)
        bad = _re.findall(r"\{+\s*(?:eqnum|eq|fig|tab|cite):[^}]*\}+", cleaned)
        if bad:
            raise AssertionError(f"{label} {name}: unexpanded ref tokens {bad[:10]}")
        # Strict check for our template tokens:
        for tok in re.findall(r"\{\{(?:cite|fig|tab|eq):[^}]+\}\}", txt):
            raise AssertionError(f"{label} {name}: unresolved token {tok}")
        assert "Fig. ?" not in txt and "Table ?" not in txt and "Eq. (?)" not in txt, f"{label}: unresolved ref in {name}"


def run_pandoc(md_path: Path, out_docx: Path, cwd: Path):
    cmd = ["pandoc", md_path.name, "-f", "markdown+tex_math_dollars", "-o", out_docx.name,
           "--resource-path=."]
    proc = subprocess.run(cmd, cwd=str(cwd), check=True, capture_output=True, text=True)
    if "Could not convert TeX math" in proc.stderr or "[WARNING]" in proc.stderr:
        raise RuntimeError(f"Pandoc warnings on {md_path.name}:\n{proc.stderr[:4000]}")
    L.polish_docx(out_docx)


def main():
    ps = load_json(DATA / "paper_stats.json")
    extra = load_json(DATA / "paper_extra_facts.json")
    frozen = load_json(DATA / "frozen_params.json")
    r20 = load_json(DATA / "rounds" / "round_20.json")
    r00 = load_json(DATA / "rounds" / "round_00.json")
    r01 = load_json(DATA / "rounds" / "round_01.json")

    # Derived U_free-normalised effective coverage means per method.
    ufree = ps["ufree"]
    uf_means = {}
    for m in ("mif_default", "nbv", "degeneracy_nbv", "visibility_cone", "feature_fmq", "gain_frontier", "gs_nbv", "normal_raster"):
        vals = [r["effective_coverage"] / ufree[r["part"]] for r in r20["rows"] if r["method"] == m]
        uf_means[m] = sum(vals) / len(vals)
    extra["ufree_norm_means"] = uf_means

    def agg_round_rows(rj, method, key):
        vals = [r[key] for r in rj["rows"] if r["method"] == method]
        return sum(vals) / len(vals) if vals else 0.0

    iterations_meta = {
        "r00_eff": agg_round_rows(r00, "mif_default", "effective_coverage"),
        "r00_feat": agg_round_rows(r00, "mif_default", "feature_effective_coverage"),
        "r01_eff": agg_round_rows(r01, "mif_default", "effective_coverage"),
        "r01_feat": agg_round_rows(r01, "mif_default", "feature_effective_coverage"),
        "r20_rows": r20["rows"],
    }

    MDIR.mkdir(parents=True, exist_ok=True)
    SDIR.mkdir(parents=True, exist_ok=True)
    mfig = MDIR / "figures"
    mfig.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for f in FIGDIR.glob("*.png"):
        im = Image.open(f)
        if im.width > 2400:
            nh = int(round(im.height * 2400.0 / im.width))
            im = im.resize((2400, nh), Image.Resampling.LANCZOS)
        im.save(mfig / f.name, format="PNG", compress_level=6, optimize=False)
    for f in FIGDIR.glob("*.pdf"):
        shutil.copy2(f, mfig / f.name)

    built = build_all(ps, extra, frozen, iterations_meta)
    blocks, meta = built["blocks"], built["meta"]

    tex = L.render_latex(blocks, meta)
    ctx_md = L.render_markdown(blocks, meta)
    check_resolved(tex, ctx_md, "manuscript")
    validate_pandoc_math(ctx_md, "manuscript")

    (MDIR / "paper.tex").write_text(tex, encoding="utf-8")
    (MDIR / "manuscript.md").write_text(ctx_md, encoding="utf-8")
    ctx = L.prepare_ctx(blocks, meta["abstract"])
    # Also scan any meta-block (graphical abstract, nomenclature) citations.
    (MDIR / "refs.bib").write_text(L.bibtex_dump(ctx["cite_order"]), encoding="utf-8")
    (MDIR / "highlights.txt").write_text("\n".join(built["highlights"]) + "\n", encoding="utf-8")
    (MDIR / "cover_letter.md").write_text(built["cover_letter"], encoding="utf-8")

    supp_blocks = build_supplementary(ps, extra, frozen)
    supp_meta = {
        "title": "Supplementary Information for: Measurement-aware information fields on the robot kinematic manifold",
        "abstract": "Supplementary frozen parameter tables, extended benchmark tables and verification tests for the MIF-ARM manuscript.",
        "keywords": ["Structured-light 3D measurement", "Supplementary material"],
        "highlights": ["Supplementary parameter and extended benchmark tables"],
        "skip_front": True,
    }
    supp_md = L.render_markdown(supp_blocks, supp_meta, title_override=supp_meta["title"])
    supp_tex = L.render_latex(supp_blocks, supp_meta)
    supp_md = re.sub(r"\*\*Table (\d+)\.\*\* Table S\d+\. ", r"**Table S\1.** ", supp_md)
    supp_tex = re.sub(r"\{Table S\d+\. ", "{", supp_tex)
    if r"\begin{document}" in supp_tex:
        nl_tex = r"\begin{document}" + "\n" + r"\renewcommand{\thetable}{S\arabic{table}}"
        supp_tex = supp_tex.replace(r"\begin{document}", nl_tex, 1)
    validate_pandoc_math(supp_md, "supplementary")
    (SDIR / "Supplementary_Information.md").write_text(supp_md, encoding="utf-8")
    (SDIR / "Supplementary_Information.tex").write_text(supp_tex, encoding="utf-8")

    run_pandoc(MDIR / "manuscript.md", MDIR / "MIF_ARM_Manuscript.docx", MDIR)
    run_pandoc(SDIR / "Supplementary_Information.md", SDIR / "Supplementary_Information.docx", SDIR)

    print("Manuscript tex lines:", len(tex.splitlines()))
    print("Manuscript md words approx:", len(ctx_md.split()))
    print("Figures embedded in LaTeX:", tex.count(r"\begin{figure}"))
    print("Tables in LaTeX:", tex.count(r"\begin{table}") - 1)  # minus nomenclature table
    print("Numbered equations:", len(ctx["eq_num"]))
    print("Cited bibliography keys:", len(ctx["cite_order"]))
    print("DOCX sizes:", (MDIR / "MIF_ARM_Manuscript.docx").stat().st_size,
          (SDIR / "Supplementary_Information.docx").stat().st_size)


if __name__ == "__main__":
    main()
