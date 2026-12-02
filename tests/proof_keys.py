"""Shared helpers for the golden-trajectory attribution chain.

The trajectory JSON grew from 13 to 17 top-level keys when collision-proof
bookkeeping (``collision_proof_status`` / ``collision_sources`` /
``collision_scope`` / ``collision_unmodeled_entities``) and the
``collision_proof_partial`` warning were appended. Appending is allowed by the
contract, but every hash change needs a single-factor attribution
(design/03 §hash log). These helpers strip exactly those additions at the byte
level so a test can prove "nothing else moved".
"""
from __future__ import annotations

import re

PROOF_KEYS = (
    "collision_proof_status",
    "collision_sources",
    "collision_scope",
    "collision_unmodeled_entities",
)
PROOF_WARNING = ("collision_proof_partial: unmodeled collision entities "
                 "prevent a complete no-collision proof")

#: SHA256 of the 13-key trajectory before the proof keys were appended. Every
#: new baseline must strip back to this value.
PRE_PROOF_SHA256 = (
    "8e2ee5511d501d0ebf5ae8590cb410cf93f12d2b54669ea27afe2ec66ddcdba7")


def strip_proof_keys(text: str) -> str:
    """Remove the four proof keys and restore ``"warnings":[]``.

    Each key must occur exactly once; a missing or duplicated key is an
    attribution failure and raises instead of silently hashing the wrong bytes.
    """
    out = text
    for key in PROOF_KEYS:
        out, count = re.subn(r'"%s":(\[[^\]]*\]|"[^"]*"),?' % re.escape(key),
                             "", out, count=1)
        if count != 1:
            raise AssertionError(f"proof key {key!r} occurs {count} times")
    warning_json = '"warnings":["%s"],' % PROOF_WARNING
    if out.count(warning_json) != 1:
        raise AssertionError("proof warning not found exactly once")
    return out.replace(warning_json, '"warnings":[],')
