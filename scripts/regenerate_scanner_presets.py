"""Regenerate the three digests of every preset under configs/scanners via save_template.

Run after any change to the preset content, the kernel digest or the semantic
canonical form. Each preset is read raw (digest keys dropped) and re-saved.
"""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
directory = root / "configs" / "scanners"
presets = sorted(directory.glob("*.json"))
if not presets:
    raise SystemExit(f"no presets under {directory}")
sys.path.insert(0, str(root / "python"))

from inspect_studio import scanner_templates as st  # noqa: E402

DIGESTS = st.DIGEST_KEYS
for path in presets:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    template = {k: v for k, v in document.items() if k not in DIGESTS}
    problems = st.validate_template(template)
    hard = [p for p in problems if not p.startswith("[unverified]")]
    if hard:
        print(path.name, "HARD", hard)
        sys.exit(1)
    out = st.save_template(template, directory, overwrite=True)
    saved = json.loads(out.read_text(encoding="utf-8"))
    print(path.name, "capability", saved["capability_digest"], "hints", len(problems) - len(hard))
