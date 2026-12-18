"""Plan input fingerprint, diff view-model and cache key (design doc §7.2).

A fingerprint is the *complete* set of semantic inputs a plan was computed
from.  Every participating domain contributes one ``sha256:<hex>`` digest; a
domain that is unknown or not provided stays ``None`` so that
:meth:`PlanInputFingerprint.is_complete` can report it instead of a placeholder
digest pretending to be complete.

Two layers, one contract
------------------------
* The **kernel** (``inspect_core.PlanInputFingerprint``) owns the hashing: its
  ``digest()`` and ``cache_key()`` are what the export gate compares and what
  the report records, so there is exactly one implementation of "same inputs".
* This module's :class:`PlanInputFingerprint` is the *transport / editing* view:
  ``None`` for "not computed yet", plus :func:`fingerprint_diff` for the UI.
  :meth:`PlanInputFingerprint.to_kernel` converts one into the other and
  :meth:`PlanInputFingerprint.digest` / :func:`cache_key` delegate to it, so a
  GUI cache hit and a kernel gate decision can never disagree.

:func:`fingerprint_from_run` builds the kernel object straight from a completed
run's inputs; that is the function the report and the export gate use.

This module stays importable without the C++ extension (the kernel import is
inside the functions that need it), exactly like :mod:`inspect_studio.config`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional

from inspect_studio import __version__ as _PACKAGE_VERSION
from inspect_studio.config import ConfigError

__all__ = [
    "CORE_SEMANTIC_VERSION",
    "DIGEST_DOMAINS",
    "FINGERPRINT_SCHEMA_VERSION",
    "PlanInputFingerprint",
    "build_fingerprint",
    "cache_key",
    "canonical_digest",
    "fingerprint_diff",
    "fingerprint_from_run",
    "is_valid_digest",
    "plan_version_for",
]

FINGERPRINT_SCHEMA_VERSION = "1.0"

#: Bumped when the CPU/GPU stage semantics change (design §9.5 parity contract).
#: Part of the fingerprint because a stage change can change a plan even when
#: every geometric input is identical.
CORE_SEMANTIC_VERSION = "cpu-ref-v1"

#: domain -> fingerprint field (declaration order of §7.2).
DIGEST_DOMAINS: Dict[str, str] = {
    "scanner_capability": "scanner_capability_digest",
    "target_spec": "target_spec_digest",
    "sampling": "sampling_digest",
    "workpiece": "workpiece_digest",
    "cell_environment": "cell_environment_digest",
    "robot_tool": "robot_tool_digest",
    "tracker": "tracker_digest",
    "fidelity": "fidelity_digest",
}

_HEX_64 = re.compile(r"\A[0-9a-fA-F]{64}\Z")

#: Keys that change without changing the input (timestamps, format versions).
#: Excluded from every canonical digest so a saved-and-reloaded config keeps its
#: fingerprint and a re-format cannot silently preserve a stale plan.
_VERSION_KEYS = frozenset({"version", "schema_version", "modified_at_utc",
                           "created_at_utc", "timestamp"})


def _kernel() -> Any:
    """Imports ``inspect_core`` lazily.

    Returns:
        The kernel module.

    Raises:
        ConfigError: When the extension is unavailable. Fingerprints are a
            correctness contract, so degrading to a Python re-implementation
            would silently produce a second definition of "same inputs".
    """
    try:
        import inspect_core as core
    except ImportError as exc:  # pragma: no cover - build without the kernel
        raise ConfigError(
            f"the inspect_core extension is required for fingerprint hashing: {exc}",
            field="inspect_core",
        ) from None
    return core


def is_valid_digest(value: Any) -> bool:
    """True for ``sha256:<64 hex>`` strings only."""
    if not isinstance(value, str) or not value.startswith("sha256:"):
        return False
    return _HEX_64.match(value[len("sha256:") :]) is not None


def _normalize_digest(value: Any, domain: str) -> Optional[str]:
    """Accepts ``sha256:<hex>`` or a bare 64-hex digest (``LoadedConfig`` shape)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"fingerprint digest for {domain!r} must be a string", field=domain)
    text = value.strip()
    if _HEX_64.match(text):
        return "sha256:" + text
    if not is_valid_digest(text):
        raise ConfigError(
            f"fingerprint digest for {domain!r} is not sha256:<64 hex>",
            field=domain,
        )
    return text


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class PlanInputFingerprint:
    """Immutable description of every semantic input of a plan (§7.2).

    Attributes mirror the JSON of §7.2 one-to-one.  Digest fields that are not
    known are ``None``; :meth:`is_complete` is the single place deciding whether
    that is acceptable.
    """

    schema_version: str = FINGERPRINT_SCHEMA_VERSION
    scanner_capability_digest: Optional[str] = None
    target_spec_digest: Optional[str] = None
    sampling_digest: Optional[str] = None
    workpiece_digest: Optional[str] = None
    cell_environment_digest: Optional[str] = None
    robot_tool_digest: Optional[str] = None
    tracker_digest: Optional[str] = None
    fidelity_digest: Optional[str] = None
    planner_version: Optional[str] = None
    backend_semantic_version: Optional[str] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        for domain, name in DIGEST_DOMAINS.items():
            value = _normalize_digest(getattr(self, name), domain)
            object.__setattr__(self, name, value)
        seed = self.seed
        if seed is not None and not _is_int(seed):
            raise ConfigError("fingerprint seed must be an int", field="seed")
        for name in ("planner_version", "backend_semantic_version"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ConfigError(f"fingerprint {name} must be a string", field=name)

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Snake_case dictionary in fixed (declaration) order."""
        return {item.name: getattr(self, item.name) for item in fields(self)}

    def canonical_json(self) -> str:
        """Deterministic JSON text: fixed key order, no whitespace, no NaN."""
        return json.dumps(
            self.to_dict(), separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )

    def digest(self) -> str:
        """``sha256:<hex>`` identity of this fingerprint, computed by the kernel.

        Delegated on purpose: the export gate and this module must not be able
        to disagree about whether two runs had the same inputs.
        """
        return self.to_kernel().digest()

    def to_kernel(self) -> Any:
        """Converts to ``inspect_core.PlanInputFingerprint``.

        ``None`` (this module's "not computed") becomes ``""`` (the kernel's
        "not computed"); every other value is copied verbatim.

        Returns:
            The kernel fingerprint, not yet validated.
        """
        core = _kernel()
        kernel = core.PlanInputFingerprint()
        for domain, name in DIGEST_DOMAINS.items():
            setattr(kernel, name, getattr(self, name) or "")
        kernel.schema_version = self.schema_version
        kernel.planner_version = self.planner_version or ""
        kernel.backend_semantic_version = self.backend_semantic_version or ""
        kernel.seed = self.seed if self.seed is not None else 0
        return kernel

    @classmethod
    def from_kernel(cls, kernel: Any) -> "PlanInputFingerprint":
        """Builds the transport object from a kernel fingerprint.

        Args:
            kernel: An ``inspect_core.PlanInputFingerprint``.

        Returns:
            The equivalent :class:`PlanInputFingerprint`; empty digests become
            ``None`` so :meth:`missing_domains` still reports them.
        """
        values: Dict[str, Any] = {}
        for _domain, name in DIGEST_DOMAINS.items():
            values[name] = getattr(kernel, name, "") or None
        seed = getattr(kernel, "seed", 0)
        values["seed"] = None if seed is None else int(seed)
        values["schema_version"] = getattr(kernel, "schema_version", FINGERPRINT_SCHEMA_VERSION)
        values["planner_version"] = getattr(kernel, "planner_version", "") or None
        values["backend_semantic_version"] = (
            getattr(kernel, "backend_semantic_version", "") or None
        )
        return cls(**values)

    # -- completeness ------------------------------------------------------
    def missing_domains(self) -> List[str]:
        """Fields that are absent, in declaration order.

        Digest fields are reported by their domain name (``scanner_capability``
        ... ``fidelity``); ``planner_version``, ``backend_semantic_version`` and
        ``seed`` are reported by their field name because they are part of the
        cache key too.
        """
        missing: List[str] = []
        for domain, name in DIGEST_DOMAINS.items():
            if getattr(self, name) is None:
                missing.append(domain)
        if self.planner_version is None or self.planner_version == "":
            missing.append("planner_version")
        if self.backend_semantic_version is None or self.backend_semantic_version == "":
            missing.append("backend_semantic_version")
        if self.seed is None:
            missing.append("seed")
        return missing

    def is_complete(self) -> bool:
        """True only when every input domain is known (fail-closed)."""
        return not self.missing_domains()


def build_fingerprint(
    *,
    loaded_config: Optional[Any] = None,
    scanner_capability_digest: Optional[str] = None,
    target_spec_digest: Optional[str] = None,
    sampling_digest: Optional[str] = None,
    workpiece_digest: Optional[str] = None,
    cell_environment_digest: Optional[str] = None,
    robot_tool_digest: Optional[str] = None,
    tracker_digest: Optional[str] = None,
    fidelity_digest: Optional[str] = None,
    planner_version: Optional[str] = None,
    backend_semantic_version: Optional[str] = None,
    seed: Optional[int] = None,
) -> PlanInputFingerprint:
    """Builds a fingerprint, back-filling robot/cell/fidelity/seed from a config.

    Explicit arguments always win.  ``loaded_config`` is read defensively with
    ``getattr``: ``effective_file_digests`` (preferred, it reflects overrides)
    or ``source_file_digests`` supply the ``robot``/``cell``/``fidelity`` roots
    and ``seed()`` the seed.  Missing attributes simply leave the domain
    ``None``.
    """
    effective: Mapping[str, Any] = {}
    source: Mapping[str, Any] = {}
    if loaded_config is not None:
        effective = getattr(loaded_config, "effective_file_digests", None) or {}
        source = getattr(loaded_config, "source_file_digests", None) or {}
        if seed is None:
            seed_method = getattr(loaded_config, "seed", None)
            if callable(seed_method):
                seed = seed_method()

    def from_config(root: str) -> Optional[str]:
        if root in effective:
            return effective[root]
        return source.get(root)

    return PlanInputFingerprint(
        scanner_capability_digest=scanner_capability_digest,
        target_spec_digest=target_spec_digest,
        sampling_digest=sampling_digest,
        workpiece_digest=workpiece_digest,
        cell_environment_digest=(
            cell_environment_digest
            if cell_environment_digest is not None
            else from_config("cell")
        ),
        robot_tool_digest=(
            robot_tool_digest if robot_tool_digest is not None else from_config("robot")
        ),
        tracker_digest=tracker_digest,
        fidelity_digest=(
            fidelity_digest if fidelity_digest is not None else from_config("fidelity")
        ),
        planner_version=planner_version,
        backend_semantic_version=backend_semantic_version,
        seed=seed,
    )


def fingerprint_diff(old: PlanInputFingerprint, new: PlanInputFingerprint) -> List[Dict[str, Any]]:
    """Lists only the fields whose value changed, as ``{domain, old, new}``.

    Feeds the "查看差异" dialog.  ``old``/``new`` may be any object exposing
    ``to_dict()``; the comparison order is the declaration order of
    :class:`PlanInputFingerprint`.
    """
    old_map = old.to_dict()
    new_map = new.to_dict()
    names = [item.name for item in fields(PlanInputFingerprint)]
    names.extend(key for key in old_map if key not in names)
    changed: List[Dict[str, Any]] = []
    for name in names:
        before = old_map.get(name)
        after = new_map.get(name)
        if before != after:
            changed.append({"domain": name, "old": before, "new": after})
    return changed


def cache_key(fingerprint: Any, plan_policy: str) -> str:
    """Cache key over a fingerprint plus the plan policy, computed by the kernel.

    A cache hit never replaces the export gate or the simulation verdict
    (§7.2); the key only identifies an immutable planner input. Accepts either
    this module's object or the kernel one, so a caller never has to care which
    layer produced it.

    Args:
        fingerprint: :class:`PlanInputFingerprint` or the kernel equivalent.
        plan_policy: Planner policy name (``production`` / ``diagnostic`` ...).

    Returns:
        ``sha256:<hex>``.
    """
    if not isinstance(plan_policy, str):
        raise ConfigError("plan_policy must be a string", field="plan_policy")
    kernel = (
        fingerprint.to_kernel()
        if isinstance(fingerprint, PlanInputFingerprint) else fingerprint
    )
    try:
        return kernel.cache_key(plan_policy)
    except AttributeError:  # pragma: no cover - defensive, wrong object type
        raise ConfigError(
            "cache_key() needs a PlanInputFingerprint (Python or kernel)",
            field="fingerprint",
        ) from None


# ---------------------------------------------------------------------------
# Per-domain digests and the run-level fingerprint
# ---------------------------------------------------------------------------
def _strip_versioning(value: Any) -> Any:
    """Drops keys that change without changing the input (timestamps, versions)."""
    if isinstance(value, Mapping):
        return {
            key: _strip_versioning(item)
            for key, item in value.items()
            if key not in _VERSION_KEYS
            and not (isinstance(key, str) and key.startswith("_note"))
        }
    if isinstance(value, list):
        return [_strip_versioning(item) for item in value]
    return value


def canonical_digest(payload: Any) -> str:
    """``"sha256:<hex>"`` of the canonical JSON of *payload*.

    Sorted keys, no whitespace, UTF-8, no NaN. The hash itself comes from the
    kernel (``sha256_hex``) so a per-domain digest here and a digest computed in
    C++ for the same logical value are the same string.

    Args:
        payload: Any JSON-serialisable value; version/timestamp keys and
            ``_note*`` documentation keys are stripped first.

    Returns:
        ``sha256:<64 hex>``.
    """
    try:
        text = json.dumps(
            _strip_versioning(payload), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
    except (TypeError, ValueError):
        # Kernel objects have no direct JSON form; their own JSON view is the
        # honest fallback, and it is deterministic.
        text = json.dumps(str(payload), sort_keys=True, ensure_ascii=False)
    return _kernel().sha256_hex(text)


#: Dataset keys that record provenance only (where the data was loaded from).
#: Hashing them made the plan fingerprint -- and therefore every cache key and
#: plan_version -- depend on the checkout directory the data happened to live
#: in; the kernel never reads them.
_PROVENANCE_KEYS = frozenset({"source_path", "source_digest"})


def _plan_dataset(value: Any) -> Any:
    """Recursively drops provenance-only keys from a dataset mirror."""
    if isinstance(value, Mapping):
        return {
            key: _plan_dataset(item)
            for key, item in value.items()
            if key not in _PROVENANCE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_plan_dataset(item) for item in value]
    return value


def fingerprint_from_run(
    scenario: Any,
    config: Any,
    *,
    scanner_capability_digest: Optional[str] = None,
    target_spec_digest: Optional[str] = None,
    sampling_digest: Optional[str] = None,
    backend_semantic_version: Optional[str] = None,
    planner_version: Optional[str] = None,
) -> Any:
    """Builds the kernel fingerprint of a completed run's inputs.

    Every digest is taken from the data the kernel actually consumed (the
    scenario's plain-data mirror plus the resolved configuration), never from
    file names or timestamps: editing a comment must not invalidate a plan, and
    re-formatting a file must not preserve a stale one.

    Args:
        scenario: The assembled scenario; its ``dataset`` is the input mirror.
        config: The loaded configuration.
        scanner_capability_digest: Digest the kernel computed from the scanner
            template. ``None`` means this run used the legacy ``sensors.json``
            block and the digest stays empty on purpose - the gate then reports
            ``scanner_capability_unverified`` instead of inventing a value.

    Returns:
        A validated ``inspect_core.PlanInputFingerprint``.
    """
    core = _kernel()
    dataset = dict(getattr(scenario, "dataset", {}) or {})
    # ``LoadedConfig.to_dict()`` is the *provenance* block (file names/digests),
    # not the four resolved documents.  Reading robot/tracker from it silently
    # yielded empty dicts, so robot kinematics, tool, tracker and external-axis
    # changes never entered the plan fingerprint or plan_version.  Use the
    # resolved documents themselves and keep to_dict only as a last-resort
    # fallback for foreign config adapters.
    documents = getattr(config, "documents", None)
    if isinstance(documents, Mapping) and documents:
        config_dict = dict(documents)
    else:
        config_dict = dict(config.to_dict()) if hasattr(config, "to_dict") else {}
    robot = dict(config_dict.get("robot") or {})
    tracker = dict(config_dict.get("tracker") or {})
    targets = dataset.get("targets", []) or []

    fingerprint = core.PlanInputFingerprint()
    fingerprint.scanner_capability_digest = scanner_capability_digest or ""
    fingerprint.target_spec_digest = target_spec_digest or canonical_digest(
        _plan_dataset(targets)
    )
    fingerprint.sampling_digest = sampling_digest or canonical_digest({
        "point_ids": [target.get("point_ids", []) for target in targets],
        "candidate_joint_angles": [
            list(row) for row in getattr(scenario, "candidate_joint_angles", [])
        ],
    })
    # ``source_path`` in the mesh mirrors is provenance (where the file was
    # loaded from).  It used to be hashed, so the same plan got a different
    # plan_version whenever the repository was checked out in another
    # directory -- tests with pinned versions passed only in one workspace.
    fingerprint.workpiece_digest = canonical_digest(
        _plan_dataset(dataset.get("workpiece", {}))
    )
    fingerprint.cell_environment_digest = canonical_digest(_plan_dataset({
        "obstacles": dataset.get("obstacles", []),
        "external_axes": robot.get("external_axes", []),
        "robot_base": robot.get("base", {}),
        "ball_cage": dataset.get("markers", {}),
    }))
    fingerprint.robot_tool_digest = canonical_digest({
        "robot": {key: value for key, value in robot.items() if key != "external_axes"},
        "sensor_type": getattr(scenario, "sensor_type", ""),
    })
    fingerprint.tracker_digest = canonical_digest(tracker)
    fingerprint.fidelity_digest = canonical_digest(
        getattr(scenario, "profile_payload", {})
    )
    fingerprint.planner_version = planner_version or f"inspect-studio-{_PACKAGE_VERSION}"
    fingerprint.backend_semantic_version = backend_semantic_version or CORE_SEMANTIC_VERSION
    seed = getattr(config, "seed", None)
    fingerprint.seed = int(seed()) if callable(seed) else 0
    fingerprint.validate()
    return fingerprint


def plan_version_for(fingerprint: Any) -> str:
    """Deterministic plan version of a fingerprint.

    The CLI has no cross-run counter, so the version is derived from the cache
    key: identical inputs get the identical version, and any input change gets a
    new one (§7.5 uses a generation counter in the GUI; the digest form is the
    stateless equivalent the report can carry).

    Args:
        fingerprint: Kernel or Python fingerprint.

    Returns:
        ``plan-<12 hex>``.
    """
    key = cache_key(fingerprint, "production")
    return "plan-" + key.split(":", 1)[1][:12]
