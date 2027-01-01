#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the complete Round-2 (R22-R41) MIF-ARM submission package for OLT.

Outputs under ``paper/infofield_mif_arm/`` (Round-1 package archived once into
``round1_archive/`` before overwriting canonical deliverable names):
  manuscript/paper.tex, manuscript/refs.bib, manuscript/manuscript.md
  manuscript/MIF_ARM_Manuscript.docx (+ .pdf when --pdf passed)
  manuscript/highlights.txt, manuscript/cover_letter.md
  supplementary/Supplementary_Information.{md,tex,docx,pdf}
  data/round2_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import paper_manuscript_lib as L  # noqa: E402
from infofield_paper_build_manuscript import validate_pandoc_math, check_resolved, run_pandoc  # noqa: E402
from paper_manuscript_v2_content import build_manuscript_v2, V2Ctx, DEV_PARTS, HOLD_PARTS  # noqa: E402
from paper_manuscript_v2_supp import build_supplementary_v2  # noqa: E402

PAPER = ROOT / "paper" / "infofield_mif_arm"
DATA = PAPER / "data"
FIGDIR = PAPER / "figures"
MDIR = PAPER / "manuscript"
SDIR = PAPER / "supplementary"

V2_FIGS = [
    "graphical_abstract_v2", "fig_v2_1_motivation", "fig_v2_2_framework", "fig_v2_3_fov_physics",
    "fig_v2_4_main_benchmark", "fig_v2_5_qualitative_3d", "fig_v2_6_closed_loop_pareto",
    "fig_v2_7_ablation", "fig_v2_8_crossarm_budget",
]


def _polish_docx_layout(path: Path) -> None:
    """Keep table rows/captions and figure+caption together in Word rendering.

    Pandoc emits plain rows without ``cantSplit`` and captions without
    ``keepLines/keepNext``, which can leave a single orphan table row or split a
    caption across pages.  This is a pure zip/XML post-processing step on the
    already generated DOCX; it does not change text or content.
    """
    import zipfile
    from xml.etree import ElementTree as ET

    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(path) as zin:
        items = {n: zin.read(n) for n in zin.namelist()}
    raw = items["word/document.xml"].decode("utf-8")
    for prefix, uri in re.findall(r'xmlns:([A-Za-z0-9_]+)="([^"]+)"', raw):
        try:
            ET.register_namespace(prefix, uri)
        except ValueError:
            pass
    root = ET.fromstring(raw)
    ns = {"w": w_ns}
    tag = "{%s}" % w_ns

    def _style(p):
        ppr = p.find("w:pPr", ns)
        if ppr is None:
            return ""
        ps = ppr.find("w:pStyle", ns)
        return ps.get(tag + "val", "") if ps is not None else ""

    def _ensure(ppr, name):
        if ppr.find("w:" + name, ns) is None:
            ET.SubElement(ppr, tag + name)

    paras = list(root.iter(tag + "p"))
    for p in paras:
        style = _style(p)
        ppr = p.find("w:pPr", ns)
        if ppr is None:
            continue
        if style == "ImageCaption":
            _ensure(ppr, "keepLines")
        if style == "CaptionedFigure":
            _ensure(ppr, "keepNext")
        if style in ("BodyText", "FirstParagraph", "Compact", "ImageCaption"):
            text = "".join(t.text or "" for t in p.iter(tag + "t")).lstrip()
            if re.match(r"^Table\s+(?:S?\d+|[0-9]+)\.\s", text):
                _ensure(ppr, "keepLines")
                _ensure(ppr, "keepNext")
    for tr in root.iter(tag + "tr"):
        trpr = tr.find("w:trPr", ns)
        if trpr is None:
            trpr = ET.Element(tag + "trPr")
            tr.insert(0, trpr)
        _ensure(trpr, "cantSplit")

    items["word/document.xml"] = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            zout.writestr(name, data)
    os.replace(tmp, path)


def archive_round1_once() -> None:
    arch = PAPER / "round1_archive"
    marker = arch / ".round1_archived"
    if marker.exists():
        return
    arch.mkdir(parents=True, exist_ok=True)
    for rel in ("manuscript/paper.tex", "manuscript/manuscript.md", "manuscript/MIF_ARM_Manuscript.docx",
               "manuscript/MIF_ARM_Manuscript.pdf", "manuscript/refs.bib", "manuscript/highlights.txt",
               "manuscript/cover_letter.md", "supplementary/Supplementary_Information.md",
               "supplementary/Supplementary_Information.tex", "supplementary/Supplementary_Information.docx",
               "supplementary/Supplementary_Information.pdf"):
        src = PAPER / rel
        if src.exists():
            shutil.copy2(src, arch / Path(rel).name)
    # Also archive Round-1 stats and frozen params (not rounds/ raw data which stay in data/rounds/).
    for nm in ("paper_stats.json", "frozen_params.json"):
        src = DATA / nm
        if src.exists():
            shutil.copy2(src, arch / nm)
    marker.write_text("Archived Round-1 (R00-R21) submission package before Round-2 build.\n", encoding="utf-8")
    print(f"Archived Round-1 manuscript package to {arch}")


def build_part_meta() -> dict:
    import open3d as o3d
    import numpy as np
    from infofield_v2_harness import PART_SPECS

    place_doc = json.loads((DATA / "placements_v2.json").read_text(encoding="utf-8")) if (DATA / "placements_v2.json").exists() else {}
    ceil_doc = json.loads((DATA / "v2_ceilings.json").read_text(encoding="utf-8")) if (DATA / "v2_ceilings.json").exists() else {}
    manifest = json.loads((ROOT / "tests" / "data" / "manifest.json").read_text(encoding="utf-8"))
    file_attr = {}
    for part in manifest.get("parts", []):
        for fname in (part.get("files") or {}).keys():
            if fname.lower().endswith(".stl"):
                file_attr[fname] = part.get("attribution", "")
    out = {}
    for p in DEV_PARTS + HOLD_PARTS:
        spec = PART_SPECS[p]
        mesh = o3d.io.read_triangle_mesh(str(ROOT / spec["path"]))
        v = np.asarray(mesh.vertices, dtype=np.float64)
        t = np.asarray(mesh.triangles, dtype=np.int64)
        s = float(spec.get("scale", 1.0))
        if s != 1.0:
            v = v * s
        bb = np.ptp(v, axis=0).tolist()
        pls = {}
        for a in ("i10", "i7", "i5"):
            rec = place_doc.get(f"{p}@{a}")
            if rec:
                pls[a] = rec["place_mm"]
        ceils = {}
        for reg in ("nominal", "spatial", "stress"):
            rec = ceil_doc.get(f"{p}@i10@{reg}")
            if rec:
                ceils[reg] = rec["geom_ceiling"]
        fname = Path(spec["path"]).name
        out[p] = {
            "bbox_mm": bb, "n_tri": int(len(t)), "license": spec.get("license", "--"),
            "origin": file_attr.get(fname) or spec.get("origin", ""), "placements": pls, "ceilings_i10": ceils,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="export DOCX to PDF via Word COM (PowerShell wrapper)")
    ap.add_argument("--skip-analysis", action="store_true", help="reuse existing data/round2_stats.json")
    args = ap.parse_args()

    for r in range(22, 42):
        if not (DATA / "rounds_v2" / f"round_{r:02d}.json").exists():
            raise SystemExit(f"Missing round_{r:02d}.json. Refusing to build incomplete submission package.")
    frozen_path = DATA / "frozen_params_v2.json"
    if not frozen_path.exists():
        raise SystemExit("Missing frozen_params_v2.json (run R36 before building).")
    frozen_doc = json.loads(frozen_path.read_text(encoding="utf-8"))

    if not args.skip_analysis:
        env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_infofield_v2_rounds.py")], check=True, env=env)

    MDIR.mkdir(parents=True, exist_ok=True)
    SDIR.mkdir(parents=True, exist_ok=True)
    mfig = MDIR / "figures"
    mfig.mkdir(parents=True, exist_ok=True)
    # Clean stale figure files in manuscript/figures (copies only; originals live in PAPER/figures).
    for f in mfig.iterdir():
        if f.is_file():
            f.unlink()
    from PIL import Image
    for nm in V2_FIGS:
        src_png = FIGDIR / f"{nm}.png"
        src_pdf = FIGDIR / f"{nm}.pdf"
        if not (src_png.exists() and src_pdf.exists()):
            raise SystemExit(f"Missing v2 figure pair for {nm} (run scripts/infofield_v2_figures.py and prepare_v2_figure_assets.py).")
        im = Image.open(src_png)
        if im.width > 2400:
            nh = int(round(im.height * 2400.0 / im.width))
            im = im.resize((2400, nh), Image.Resampling.LANCZOS)
        im.save(mfig / src_png.name, format="PNG", compress_level=6)
        shutil.copy2(src_pdf, mfig / src_pdf.name)

    part_meta = build_part_meta()
    c = V2Ctx(DATA, frozen_doc, part_meta, {})
    built = build_manuscript_v2(c)
    blocks, meta = built["blocks"], built["meta"]

    tex = L.render_latex(blocks, meta)
    md = L.render_markdown(blocks, meta)
    check_resolved(tex, md, "manuscript")
    validate_pandoc_math(md, "manuscript")

    archive_round1_once()
    (MDIR / "paper.tex").write_text(tex, encoding="utf-8")
    (MDIR / "manuscript.md").write_text(md, encoding="utf-8")
    ctx = L.prepare_ctx(blocks, meta["abstract"])
    (MDIR / "refs.bib").write_text(L.bibtex_dump(ctx["cite_order"]), encoding="utf-8")
    (MDIR / "highlights.txt").write_text("\n".join(built["highlights"]) + "\n", encoding="utf-8")
    (MDIR / "cover_letter.md").write_text(built["cover_letter"], encoding="utf-8")

    supp_blocks = build_supplementary_v2(c)
    supp_meta = {
        "title": "Supplementary Information for: Coverage–travel trade-offs of measurement-aware viewpoint planning for robot-mounted structured-light inspection",
        "abstract": "Frozen parameters, integrity hashes, baseline provenance, extended held-out benchmark tables, common-mask RMSE tests, threshold sensitivity, cross-arm transfer, ablation and budget tables for MIF-ARM.",
        "keywords": ["Structured-light 3D measurement", "Supplementary material"],
        "highlights": ["Supplementary parameter and extended benchmark tables"],
        "skip_front": True,
    }
    supp_md = L.render_markdown(supp_blocks, supp_meta, title_override=supp_meta["title"])
    supp_tex = L.render_latex(supp_blocks, supp_meta)
    supp_md = re.sub(r"\*\*Table (\d+)\.\*\* Table S\d+\. ", r"**Table S\1.** ", supp_md)
    supp_tex = re.sub(r"\{Table S\d+\. ", "{", supp_tex)
    if r"\begin{document}" in supp_tex:
        supp_tex = supp_tex.replace(r"\begin{document}", r"\begin{document}" + "\n" + r"\renewcommand{\thetable}{S\arabic{table}}", 1)
    validate_pandoc_math(supp_md, "supplementary")
    (SDIR / "Supplementary_Information.md").write_text(supp_md, encoding="utf-8")
    (SDIR / "Supplementary_Information.tex").write_text(supp_tex, encoding="utf-8")

    run_pandoc(MDIR / "manuscript.md", MDIR / "MIF_ARM_Manuscript.docx", MDIR)
    run_pandoc(SDIR / "Supplementary_Information.md", SDIR / "Supplementary_Information.docx", SDIR)
    _polish_docx_layout(MDIR / "MIF_ARM_Manuscript.docx")
    _polish_docx_layout(SDIR / "Supplementary_Information.docx")

    print("Manuscript tex lines:", len(tex.splitlines()))
    print("Manuscript md words approx:", len(md.split()))
    print("Figures embedded in LaTeX:", tex.count(r"\begin{figure}"))
    print("Tables in LaTeX:", tex.count(r"\begin{table}") - 1)
    print("Numbered equations:", len(ctx["eq_num"]))
    print("Cited bibliography keys:", len(ctx["cite_order"]))
    print("Supplementary tables count:", len(re.findall(r"\*\*Table S\d+\.\*\*", supp_md)))
    print("DOCX sizes:", (MDIR / "MIF_ARM_Manuscript.docx").stat().st_size, (SDIR / "Supplementary_Information.docx").stat().st_size)

    if args.pdf:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_word_pdf_export.py")], check=True)


if __name__ == "__main__":
    main()
