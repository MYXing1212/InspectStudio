"""Replan orchestration: snapshot, worker submission, stale-result
guard, progress strip and committing an accepted plan.

Split out of ``sim.studio_gui._StudioWorkspace`` (2026-12-20 audit, D5).
Methods are unchanged; they run on the workspace instance (``self``) and
rely on the attributes it initialises.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Mapping, Optional

import numpy as np

from sim import studio_errors, studio_state
from sim.studio_constants import (  # noqa: F401
    _plan_inputs,
)

__all__ = ["StudioReplanMixin"]


class StudioReplanMixin:
    """Replan orchestration on the workspace instance."""

    def _on_replan_clicked(self) -> None:
        if self.on_replan is None:
            self.state.last_action = "replan:no-callback"
            self._status_hint = "无规划回调（只读视图）"
            self._refresh_labels()
            return
        failure = ""
        # The worker result supplies the replacement fingerprint, so the
        # queued plan-start action is emitted only after that result exists.
        # This keeps controller and payload snapshots identical.
        try:
            replacement = self.on_replan(self._replan_snapshot())
        except Exception as exc:  # replan failures must not close the viewer
            replacement = None
            failure = f"{type(exc).__name__}: {exc}"
            self.state.last_action = f"replan:rejected:{failure}"
        self._finish_replan(replacement, failure)

    def _replan_snapshot(self) -> Dict[str, Any]:
        """State snapshot handed to ``on_replan``, plus the imported part.

        ``part_plan`` carries what the planner needs to reproduce the part on
        screen: the file, the translation applied at import and the
        operator's workpiece pose (about the raw-bounds pivot).  The turntable
        is not included -- it is a jog of the configured external axis, not a
        placement.  Built on the render thread; the worker only reads it.
        """
        snapshot = self.state.to_dict()
        part = str(getattr(self.state, "part_path", "") or "")
        if part and getattr(self, "_imported_mesh", None) is not None:
            try:
                # A part attached to an external axis follows that axis in the
                # plan as well; the standalone path keeps the historical
                # placement delta (the built-in turntable is a jog, not a
                # placement).
                posed = bool(getattr(self.state, "workpiece_load", None))
                pose = np.asarray(
                    self._workpiece_transform()
                    if posed and hasattr(self, "_workpiece_transform")
                    else self._object_transform("workpiece"),
                    dtype=float,
                )
            except Exception:  # pragma: no cover - no geometry yet
                pose = np.eye(4, dtype=float)
            snapshot["part_plan"] = {
                "path": part,
                "translation": [float(v) for v in getattr(self, "_part_translation", (0.0, 0.0, 0.0))],
                "pose": [[round(float(v), 9) for v in row] for row in pose.tolist()],
            }
        else:
            snapshot["part_plan"] = None
        from sim import external_axes

        signature = external_axes.signature(
            getattr(self.state, "external_objects", None),
            getattr(self.state, "workpiece_load", None),
        )
        if getattr(self, "_fixture_active", False) and getattr(
            self, "_fixture_bounds", None
        ):
            signature = f"{signature}|door_fixture:{self._fixture_bounds}"
        snapshot["external_plan_signature"] = signature
        builder = getattr(self, "_external_solid_obstacles", None)
        try:
            obstacles = list(builder() if builder is not None else [])
        except Exception:  # pragma: no cover - partially built workspace
            obstacles = []
        fixture_builder = getattr(self, "_fixture_planner_obstacles", None)
        if callable(fixture_builder):
            try:
                obstacles.extend(fixture_builder())
            except Exception:  # pragma: no cover - fixture geometry optional
                pass
        snapshot["external_obstacles"] = obstacles
        return snapshot

    def _request_replan(self) -> None:
        """Starts a plan off the UI thread and paints the busy state.

        The planner is synchronous and takes seconds.  Called from the button
        callback it froze the frame: the canvas kept the old picture, the
        button stayed lit, and nothing on screen said "working".  The call now
        runs in a single-worker pool; the pump collects the result and the
        progress strip animates while it runs.  Every path that cannot use the
        pool (no callback, pool setup failed) falls back to the synchronous
        call, so the command never silently does nothing.
        """
        if getattr(self, "on_replan", None) is None:
            self._on_replan_clicked()
            return
        if getattr(self, "_replan_future", None) is not None:
            self._status_hint = "规划已在进行中，请稍候"
            return
        self._plan_busy_since = time.perf_counter()
        self._plan_done_until = 0.0
        self._set_plan_progress(0.08, "规划中…正在评估可达性与可见性")
        try:
            if self._replan_executor is None:
                self._replan_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="inspect-replan"
                )
            snapshot = self._replan_snapshot()
            # Remember what the worker plans with: the form stays editable
            # while it runs, so the result may describe superseded inputs.
            self._replan_inputs = _plan_inputs(snapshot)
            self._replan_future = self._replan_executor.submit(self.on_replan, snapshot)
        except Exception:  # pragma: no cover - thread pool unavailable
            self._replan_future = None
            self._on_replan_clicked()

    def _pump_replan(self) -> None:
        """Collects a worker result and animates the progress strip."""
        future = getattr(self, "_replan_future", None)
        if future is None:
            # Settle the bar once the "done" window expires.
            done_until = float(getattr(self, "_plan_done_until", 0.0))
            if done_until and time.perf_counter() >= done_until:
                self._plan_done_until = 0.0
                self._set_plan_progress(0.0, None, hide=True)
            return
        elapsed = time.perf_counter() - float(getattr(self, "_plan_busy_since", 0.0))
        if not future.done():
            # Indeterminate sweep: the planner reports no progress, so a fixed
            # 30-80 % band is the honest encoding -- it never claims to be
            # nearly finished.
            self._set_plan_progress(
                0.3 + 0.5 * (0.5 + 0.5 * math.sin(elapsed * 3.2)),
                "规划中…正在评估可达性与可见性",
            )
            return
        self._replan_future = None
        failure = ""
        try:
            replacement = future.result()
        except Exception as exc:
            replacement = None
            failure = f"{type(exc).__name__}: {exc}"
            self.state.last_action = f"replan:rejected:{failure}"
        self._finish_replan(replacement, failure)

    def _on_view_plan_clicked(self) -> None:
        """Runs the selected viewpoint-planning method on the loaded part.

        This is the switch the survey asks for: the same part, the same sensor
        cone, five planning methods, and a visible metric for each (view count,
        coverage, path length, rejection reasons).  It is deliberately local --
        the kernel still owns the trajectory -- so comparing methods never
        touches the committed plan.  When ``feature_fmq`` is selected, the
        manually ticked CAD features (in the current workpiece pose) are handed
        to the planner as explicit :class:`FeatureRegion` contours.
        """
        from sim import cad_features, planning_methods

        workpiece = self._preview_workpiece()
        surface = planning_methods.SurfaceModel.from_mapping(workpiece)
        if len(surface) == 0:
            self._set_view_plan_summary("视点规划：当前场景没有工件网格")
            return
        cone = self._planning_cone()
        bounds = surface.vertices.max(axis=0) - surface.vertices.min(axis=0)
        diagonal = float(np.linalg.norm(bounds)) if len(bounds) else 0.0
        spacing = float(np.clip(diagonal * 0.06, 8.0, 60.0))
        method = str(getattr(self.state, "planning_method", "normal_raster"))
        selected_features = (
            self._selected_feature_mappings() if method == "feature_fmq" else []
        )
        feature_regions: Any = ()
        if selected_features:
            try:
                transform = None
                getter = getattr(self, "_workpiece_transform", None)
                if callable(getter):
                    transform = getter()
                feature_regions = tuple(
                    cad_features.feature_regions(selected_features, transform=transform)
                )
            except Exception as exc:  # pragma: no cover - defensive, shown to user
                self._set_view_plan_summary(
                    f"视点规划失败：特征转换错误 {type(exc).__name__}: {exc}"
                )
                return
        scene = planning_methods.PlanningScene(
            surface, cone, features=feature_regions
        )
        options = {
            "spacing_mm": spacing,
            "min_spacing_mm": max(3.0, spacing * 0.35),
            "target_fraction": float(getattr(self.state, "target_coverage", 0.98)),
        }
        try:
            result = planning_methods.plan(scene, method, **options)
        except Exception as exc:  # pragma: no cover - defensive, shown to the user
            self._set_view_plan_summary(f"视点规划失败：{type(exc).__name__}: {exc}")
            return
        self.view_plan = result.to_payload()
        text = self._view_plan_text(result)
        if selected_features:
            text += f" · 已选特征 {len(selected_features)}"
            stats = result.stats if isinstance(getattr(result, "stats", None), Mapping) else {}
            reports = stats.get("feature_reports")
            if isinstance(reports, (list, tuple)):
                failing = [
                    str(report.get("id", ""))
                    for report in reports
                    if isinstance(report, Mapping) and not report.get("feasible")
                ]
                if failing:
                    shown = "/".join(failing[:4])
                    more = "…" if len(failing) > 4 else ""
                    text += f" · 不可测 {shown}{more}"
        elif method == "feature_fmq":
            text += " · 未选特征：自动提取"
        self._set_view_plan_summary(text)
        reports_map: Dict[str, Dict[str, Any]] = {}
        if method == "feature_fmq" and selected_features:
            stats = (
                result.stats
                if isinstance(getattr(result, "stats", None), Mapping)
                else {}
            )
            reports = stats.get("feature_reports")
            if isinstance(reports, (list, tuple)):
                for report in reports:
                    if isinstance(report, Mapping) and report.get("id"):
                        reports_map[str(report["id"])] = dict(report)
        self._feature_plan_reports = reports_map
        if selected_features and not str(getattr(self, "_feature_active_id", "") or ""):
            self._feature_active_id = str(selected_features[0].get("id", ""))
        for hook_name in (
            "_populate_feature_list",
            "_sync_feature_detail",
            "_sync_feature_summary",
        ):
            hook = getattr(self, hook_name, None)
            if callable(hook):
                try:
                    hook()
                except Exception:  # pragma: no cover - bare test workspace
                    pass

    def _planning_cone(self):
        """Sensor cone for the planner, taken from the live scanner geometry."""
        from sim import planning_methods

        geometry = None
        getter = getattr(self, "_scanner_view_geometry", None)
        if callable(getter):
            try:
                geometry = getter()
            except Exception:  # pragma: no cover - geometry optional in tests
                geometry = None
        if geometry is None:
            return planning_methods.ScanCone()
        return planning_methods.ScanCone(
            fov_width_deg=float(getattr(geometry, "fov_width_deg", 45.0)),
            fov_height_deg=float(getattr(geometry, "fov_height_deg", 30.0)),
            working_distance_mm=float(getattr(geometry, "working_distance_mm", 500.0)),
            dof_min_mm=float(getattr(geometry, "dof_min_mm", 350.0)),
            dof_max_mm=float(getattr(geometry, "dof_max_mm", 650.0)),
        )

    @staticmethod
    def _view_plan_text(result: Any) -> str:
        audit = "、".join(
            f"{label}{count}" for label, count in (
                ("遮挡", result.audit.get("occluded", 0)),
                ("超视角", result.audit.get("incidence", 0)),
                ("景深外", result.audit.get("dof", 0)),
                ("GSD超限", result.audit.get("gsd", 0)),
                ("不可达", result.audit.get("unreachable", 0)),
            ) if count
        )
        stats = result.stats if isinstance(getattr(result, "stats", None), Mapping) else {}
        verdicts = stats.get("verdicts") if isinstance(stats.get("verdicts"), Mapping) else {}
        undecidable = int(
            verdicts.get("undecidable", stats.get("undecidable_probes", 0)) or 0
        )
        label = result.to_payload().get("label") or result.method
        feature_total = int(stats.get("feature_total", 0) or 0)
        feature_ok = int(stats.get("feature_feasible", 0) or 0)
        feature_note = (
            f" · 特征可测 {feature_ok}/{feature_total}" if feature_total > 0 else ""
        )
        observability = (
            stats.get("observability")
            if isinstance(stats.get("observability"), Mapping)
            else {}
        )
        observability_note = ""
        if observability:
            if observability.get("reliable"):
                observability_note = " · 位姿可观"
            else:
                modes = observability.get("degenerate_modes") or []
                count = len(modes) if isinstance(modes, (list, tuple)) else 0
                observability_note = f" · 位姿退化 {int(count)} 向"
        return (
            f"视点规划：{label} · {len(result.viewpoints)} 个视点"
            f" · 覆盖率 {result.coverage_fraction * 100:.1f}%"
            f" · 行程 {result.path_length_mm:.0f} mm"
            + (f" · 淘汰 {audit}" if audit else "")
            + (f" · 无法判定 {undecidable}" if undecidable else "")
            + feature_note
            + observability_note
        )

    def _set_view_plan_summary(self, text: str) -> None:
        dpg = self.dpg
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None and self._has_item("view_plan_summary"):
            try:
                set_value("view_plan_summary", text)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _set_plan_progress(
        self, value: float, text: Optional[str], hide: bool = False
    ) -> None:
        """Writes the progress strip and the action-bar caption."""
        dpg = self.dpg
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None:
            try:
                set_value("plan_progress", max(0.0, min(1.0, float(value))))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        configure = getattr(dpg, "configure_item", None)
        if configure is not None:
            try:
                configure("plan_progress", show=not hide)
                idle = bool(hide or getattr(self, "_replan_future", None) is None)
                has_part = bool(getattr(self.state, "part_path", ""))
                configure("btn_replan_primary", enabled=bool(idle and has_part))
                configure("btn_tb_replan", enabled=bool(idle and has_part))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if text is not None and self._has_item("plan_bar_state"):
            try:
                set_value("plan_bar_state", text)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _finish_replan(self, replacement: Any, failure: str) -> None:
        """Shared tail: apply a replacement or report a rejection.

        Extracted from ``_on_replan_clicked`` so the synchronous path (tests,
        no-pool hosts) and the worker path end in exactly the same state.
        """
        if replacement is None:
            if not failure:
                failure = "回调返回空结果"
                self.state.last_action = "replan:rejected:empty"
            self._plan_done_until = 0.0
            self._set_plan_progress(1.0, f"规划失败：{failure}", hide=True)
            if getattr(self, "view_model", None) is not None:
                self._vm_queue(("plan_failed", {"message": failure}))
            # Do NOT confirm. Confirming clears ``dirty_parameters`` and makes the
            # status bar say "已同步", but nothing was applied -- the scene is
            # still the previous plan. Keeping the dirty flag is the honest state
            # and keeps the replan button meaningful.
            error = self._report_error(
                studio_errors.error_from_reason(
                    code="PLAN-REJECTED",
                    title="重新规划被拒绝",
                    detail=failure,
                    recovery=(
                        "按诊断页的阻断原因修改参数后再次规划；当前场景仍是"
                        "上一次结果，未做任何改动。"
                    ),
                    action="retry",
                    context={"last_action": self.state.last_action},
                    expected=False,
                ),
                source="plan",
                retry=self._request_replan,
            )
            # The chip carries the code, but the status line must still say
            # *why*: losing the reason was the original defect this path fixed.
            self._status_hint = (
                f"重新规划被拒绝：{failure}"
                f"（参数未应用，当前场景仍是上一次结果）· {error.code}"
            )
            self._refresh_labels()
            return
        planned_with = getattr(self, "_replan_inputs", None)
        self._replan_inputs = None
        if planned_with is not None and planned_with != _plan_inputs(self._replan_snapshot()):
            # The operator edited a planning parameter while the worker ran.
            # Installing the result would clear the dirty flag and show
            # "参数已同步" next to values the plan was never built from (the
            # controller only learns about the generation after the worker
            # returns, so its edit-sequence guard cannot see these edits).
            # Discard it, as the replanning contract does for stale results.
            self._plan_done_until = 0.0
            self._set_plan_progress(1.0, "规划结果已丢弃：规划期间参数已修改", hide=True)
            self.state.last_action = "replan:discarded:params_changed"
            self._status_hint = (
                "规划期间参数已修改，本次结果未应用（场景仍是上一次结果）"
                "· 按 F5 用当前参数重新规划"
            )
            self._refresh_labels()
            return
        fingerprint = replacement.get("input_fingerprint") or {}
        snapshot_digest = str(fingerprint.get("digest") or "") or None
        self._plan_done_until = time.perf_counter() + 1.6
        self._set_plan_progress(1.0, "规划完成 · 参数已同步", hide=False)
        # The parameters on screen are now the ones the plan was built from.
        self._params_dirty = False
        if getattr(self, "view_model", None) is not None:
            # Commit the immutable replacement before changing the rendered
            # scene or clearing the dirty marker.
            self._vm_queue(
                ("plan_started", {"snapshot_digest": snapshot_digest}),
                ("plan_applied", {"payload": dict(replacement)}),
            )
            self._status_hint = "重新规划完成，正在提交证据…"
            self._refresh_labels()
            return
        self._apply_committed_replan(replacement)

    def _apply_committed_replan(self, replacement: Mapping[str, Any]) -> None:
        """Installs a replacement only after the controller accepted it."""
        new_level = replacement.get("fidelity_level")
        if new_level in studio_state.FIDELITY_LEVELS:
            self.state.fidelity = str(new_level)
        self.payload.update(dict(replacement))
        # Keep the HUD tracker threshold aligned with the plan that was just
        # accepted: the plan's configured minimum matched-marker gate is the
        # same hard criterion the HUD should grade against.
        params = replacement.get("parameters") or {}
        engine = getattr(self, "_score_engine", None)
        if engine is not None and isinstance(params, Mapping):
            raw = params.get("tracker_min_matched")
            if (
                isinstance(raw, (int, float))
                and not isinstance(raw, bool)
                and int(raw) >= 1
            ):
                try:
                    from dataclasses import replace as _replace_score_config

                    engine.config = _replace_score_config(
                        engine.config, tracker_min_matched=int(raw)
                    )
                except Exception:  # pragma: no cover - defensive
                    pass
        # A replan mutates the payload in place, so its ``id`` (part of the
        # scene signature) is unchanged. Invalidate explicitly to avoid
        # serving stale geometry from the cache.
        self._scene_signature_cache = None
        stations = len(replacement.get("station_link_frames") or [])
        self.state.station_count = stations
        self.state.station_index = 0 if stations else -1
        self._replans += 1
        studio_state.apply_action(self.state, {"kind": "confirm"})
        self.state.last_action = "replan:applied"
        self._status_hint = f"重新规划已应用（第 {self._replans} 次）"
        part_plan = replacement.get("studio_part_plan")
        if isinstance(part_plan, Mapping):
            # Say what was planned: the imported file, and whether its targets
            # are the auto-generated default rather than an authored spec.
            name = os.path.basename(str(part_plan.get("source_path") or ""))
            if part_plan.get("auto_targets"):
                targets = f"自动目标：朝上表面 {part_plan.get('auto_sample_count')} 点"
            else:
                targets = f"目标规格：{os.path.basename(str(part_plan.get('target_spec') or ''))}"
            self._status_hint += f" · 规划对象 {name}（{targets}）"
        self._scene_dirty = True
        # A new plan starts at its first station: the old frozen timeline frame
        # belongs to the superseded plan and the old cursor key would make
        # _sync_simulation_pose skip the new frame 0 when counts/digests match.
        self._timeline_frame = None
        self._vm_cursor_key = None
        self._sync_station_pose(align_cursor=False)
        self._score_final_dirty = True
        # Fidelity / sensor may have changed: the measurability predicate is
        # built from those, so the overlay has to be rebuilt, not just refreshed.
        self._reset_scan_overlay()
        self._queue_previews()
        # The first successful planning run turns "开始规划" into a replan
        # command; the pinned bar and the toolbar share the wording.
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None:
            label = "重新规划  F5" if self._replans else "开始规划  F5"
            for tag in ("btn_replan_primary", "btn_tb_replan"):
                if not self._has_item(tag):
                    continue
                try:
                    configure(tag, label=label)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        # Every applied planning replacement leaves a portable bundle behind;
        # the CLI replan path writes the same content-addressed directory.
        try:
            self._export_plan_bundle_now()
        except Exception:  # pragma: no cover - export must never break apply
            pass
        rebuild_tp = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild_tp is not None:
            rebuild_tp()
        self._refresh_labels()
