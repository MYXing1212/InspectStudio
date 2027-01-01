#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-freeze end-to-end pipeline for Round 2 (run after frozen_choice_v2.json exists).

Steps:
  1. Formal rounds R36--R41 (frozen parameters, SHA-256 verified from R36 onward).
  2. Qualitative 3D figure assets (prepare_v2_figure_assets.py).
  3. All 8 publication figures + graphical abstract (infofield_v2_figures.py).
  4. Statistics JSON + bilingual-source manuscript/Supplementary LaTeX/MD/DOCX/BibTeX.
  5. Word COM export to PDF (run_word_pdf_export.py).

Each step runs as a fresh Python subprocess so Windows spawn workers import clean code.
Logs go to stdout/stderr (redirect when launching in background).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(name: str, script: str, extra: list[str] | None = None) -> None:
    cmd = [str(ROOT / ".venv" / "Scripts" / "python.exe"), str(ROOT / script)] + list(extra or [])
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    print(f"\n==================== STEP {name}: {' '.join(cmd)} ====================", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"Step {name} failed with exit code {proc.returncode} after {time.time() - t0:.1f}s")
    print(f"STEP {name} OK in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    choice = ROOT / "paper" / "infofield_mif_arm" / "data" / "frozen_choice_v2.json"
    if not choice.exists():
        raise SystemExit(f"Missing {choice}; write frozen_choice_v2.json first.")
    run_step("R36-R41 formal rounds", "scripts/run_infofield_v2_iterations.py", ["--rounds", "36-41", "--workers", "12"])
    run_step("figure assets", "scripts/prepare_v2_figure_assets.py")
    run_step("figures", "scripts/infofield_v2_figures.py")
    run_step("manuscript build + PDF", "scripts/infofield_paper_build_manuscript_v2.py", ["--pdf"])
    print("POST-FREEZE PIPELINE COMPLETED SUCCESSFULLY.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
