"""Status banner, export gate and timeline panel of the ribbon (design §10.6/§8.3).

The workspace stays a viewer: this mixin only *renders* what
:class:`inspect_studio.studio_view_model.StudioViewModel` already decided, and
every DearPyGui callback here does one thing -- queue an action.  The pump
applies the queue, advances playback from the wall clock and writes the widgets
back, so no callback walks a scene, runs a planner or touches the timeline.

Two rules that are easy to get wrong and are pinned by tests:

* the export button is disabled by *theme* (``_set_disabled_look``), because
  DearPyGui 2.3.1 paints a disabled item in the accent colour and a dead button
  that still looks live reads as a broken command;
* the scrub slider is never written back while the operator drags it.  A
  ``seek_fraction`` callback keeps a short lease (``_vm_scrub_until``) during
  which the pump leaves the widget alone.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from inspect_studio.replanning import DirtyDomain
from sim import studio_ui

__all__ = ["DIRTY_KIND_DOMAINS", "StudioViewMixin"]

#: Ribbon parameter kind -> dirty domain (§7.1).  Only these six controls are
#: semantic; a camera move, layer toggle or playback speed is not.
DIRTY_KIND_DOMAINS: Dict[str, Tuple[DirtyDomain, str]] = {
    "fidelity": (DirtyDomain.PLANNER, "fidelity.level"),
    "sensor": (DirtyDomain.SCANNER, "scanner.type"),
    "target_coverage": (DirtyDomain.TARGET, "planner.target_coverage"),
    "safety_margin": (DirtyDomain.ROBOT, "robot.collision.safety_margin_mm"),
    "tracker_n_min": (DirtyDomain.TRACKER, "fidelity.tracker_n_min"),
    "occlusion": (DirtyDomain.SCANNER, "scanner.occlusion_enabled"),
}

#: Banner severity -> text colour (RGB 0-255).  Red is reserved for a hard
#: failure: a stale plan is a warning the operator must act on, not an error.
BANNER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "ok": (86, 176, 108),
    "info": (86, 148, 196),
    "warn": (214, 162, 60),
    "error": (208, 84, 84),
}

#: Severity -> leading glyph.  Colour alone is not an accessible encoding: the
#: glyph and the headline wording must change together with it.
_STATUS_GLYPHS: Dict[str, str] = {
    "ok": "√",
    "info": "…",
    "warn": "▲",
    "error": "×",
}


def _format_evidence(evidence: Mapping[str, Any]) -> str:
    """One-line fail-closed evidence summary for the banner."""
    if not evidence:
        return "证据：未提供（按仿真专用 · 证明 partial · 标定未验证处理）"
    scope = "仿真专用" if evidence.get("simulation_only", True) else "实机"
    proof = str(evidence.get("proof_status") or "partial")
    strict = "严格 CCD" if evidence.get("strict_ccd") else "近似 swept"
    calibration = str(evidence.get("calibration") or "unverified")
    unresolved = evidence.get("unresolved", 0)
    export = "放行" if evidence.get("export_allowed") else "阻断"
    return (
        f"证据：{scope} · 证明 {proof}（{strict}）· 标定 {calibration} · "
        f"未解析 {unresolved} 项 · 导出{export}"
    )

_TIME_BASIS_LABELS = {
    "motion_timing": "运动学时序（s）",
    "complete": "运动学时序（s）",
    "normalized": "归一化（0–1）",
    "unavailable": "不可用",
}

#: Seconds the pump must not touch the slider after a drag callback.
SCRUB_LEASE_S = 0.35

#: Banner rows that live above the body.  Their height depends on how many
#: lines the message wraps to, so a text change invalidates the vertical
#: layout, not just the pixel content.
_BANNER_ROWS = frozenset({"vm_banner", "vm_banner_detail", "vm_banner_evidence"})


class StudioViewMixin:
    """Banner + simulation panel, mixed into ``_StudioWorkspace``."""

    # -- setup -------------------------------------------------------------
    def _init_view_model(self, view_model: Optional[Any] = None) -> None:
        self.view_model = view_model
        #: ``[(action, kwargs), ...]`` queued by callbacks, applied in pump().
        self._vm_pending: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None
        self._vm_last_tick = 0.0
        self._vm_scrub_until = 0.0
        self._vm_cursor_key: Optional[Tuple[Any, ...]] = None
        self._timeline_frame: Optional[Mapping[str, Any]] = None
        self._vm_last_hud: Optional[Dict[str, Any]] = None

    def _build_status_banner(self) -> None:
        """Top-of-window plan/gate banner plus the export button.

        Four zones: a status icon, the Chinese headline, one primary next
        action, and the export button; the reason and evidence summary sit on
        the lines below.  Colour is never the only carrier -- the icon glyph and
        the wording both change with severity, so a red/green-blind operator can
        still read the state.
        """
        dpg = self.dpg
        wrap = max(280, self._geometry().window_w - 40)
        with dpg.group(horizontal=True, tag="vm_banner_row"):
            dpg.add_text("●", tag="vm_banner_icon")
            dpg.add_text("规划状态：—", tag="vm_banner")
            dpg.add_button(
                label="重新规划",
                tag="btn_banner_action",
                callback=self._on_banner_action,
                width=140,
            )
            dpg.add_button(
                label="导出…",
                tag="btn_export",
                callback=self._on_export_clicked,
                width=120,
            )
        caption = getattr(self, "_caption_font", None)
        for tag in ("vm_banner_detail", "vm_banner_evidence"):
            item = dpg.add_text("", tag=tag, wrap=wrap)
            # Evidence is a consult-at-need readout, not a headline: caption
            # tier keeps it from competing with the plan state above it.
            if caption is not None:
                caption(item)
        # The banner used to own a paragraph of yellow text in the middle of
        # the top chrome.  Its state now lives at the far left of the bottom
        # status bar; the widgets stay in the tree because the view model and
        # its tests address them by tag, but they cost no vertical space.
        # Hiding must happen *after* the two text items are created -- asking
        # DPG to configure a tag that does not exist yet is a silent no-op.
        configure = getattr(dpg, "configure_item", None)
        if configure is not None:
            for tag in ("vm_banner_row", "vm_banner_detail", "vm_banner_evidence"):
                try:
                    configure(tag, show=False)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        self._set_disabled_look("btn_export", True)

    def _on_banner_action(self) -> None:
        """Queues the banner's primary action; never runs it on this thread."""
        hud = getattr(self, "_vm_last_hud", None) or {}
        action = (hud.get("banner") or {}).get("next_action") or {}
        command = str(action.get("command") or "")
        if command == "export":
            self._on_export_clicked()
            return
        if command not in ("replan", "diagnostics", "simulation"):
            self._status_hint = "当前状态没有可执行的下一步"
            return
        pending = getattr(self, "_pending_keys", None)
        if pending is None:
            pending = self._pending_keys = []
        pending.append(command)

    def _on_gate_action(
        self, _sender: Any = None, _app_data: Any = None, ident: Any = None
    ) -> None:
        """Queues the fix a failed gate row offers.  Never runs it inline."""
        entry = studio_ui.GATE_ACTIONS.get(str(ident or ""))
        if not entry:
            return
        _label, command = entry
        queue = getattr(self, "_queue_command", None)
        if queue is not None:
            queue(command)
            return
        pending = getattr(self, "_pending_keys", None)
        if pending is None:
            pending = self._pending_keys = []
        pending.append(command)

    def _build_simulation_tab(self) -> None:
        """Step ⑤ 规划结果: the gate checklist first, replay controls second.

        The old tab put six transport buttons above one red sentence that said
        the export was blocked.  A checklist answers "what is missing" in one
        glance, the export button greys itself out until every row passes, and
        the replay controls fold away -- they observe, they do not decide.
        """
        dpg = self.dpg
        width = max(160, int(self._geometry().panel_w) - 60)
        with dpg.group(
            tag="step_body_export",
            show=(getattr(self, "_current_step", "plan") == "export"),
        ):
            with self._card_container("card_gate", show=True):
                self._card_title(
                    "仿真检查",
                    tip="逐项检查导出前置条件；任一未通过时，导出按钮保持不可用。",
                    state="0/5 通过",
                    state_tag="gate_summary",
                )
                # A red row that only says "62% < 85%" is blame, not guidance.
                # Every failing row carries its fix inline (audit §2.3), and the
                # link is hidden the moment the row passes.
                for ident, label, _target in studio_ui.GATE_ITEMS:
                    action_label, _command = studio_ui.GATE_ACTIONS.get(
                        ident, ("", "")
                    )
                    with dpg.group(horizontal=True):
                        dpg.add_text(
                            f"○ {label}",
                            tag=f"gate_row_{ident}",
                            wrap=max(120, width - 132),
                        )
                        if action_label:
                            fix = dpg.add_button(
                                label=action_label,
                                tag=f"gate_act_{ident}",
                                width=112,
                                show=False,
                                callback=self._on_gate_action,
                                user_data=ident,
                            )
                            self._apply_item_theme(fix, "studio_theme_link")
            with self._card_container("card_export", show=True):
                self._card_title(
                    "导出",
                    tip="导出内容包含轨迹、站点位姿与门禁结论；缺项时整个导出被拒绝。",
                )
                self._form_row(
                    "时间基准",
                    lambda width: dpg.add_text("—", tag="sim_time_basis"),
                )
                readout = dpg.add_text("", tag="sim_readout", wrap=self._wrap())
                self._caption_font(readout)
                reasons = dpg.add_text(
                    "", tag="sim_gate_reasons",
                    color=studio_ui.PALETTE["text_dim"], wrap=self._wrap(),
                )
                self._caption_font(reasons)
                export_btn = dpg.add_button(
                    label="导出结果…",
                    tag="btn_export_result",
                    width=width,
                    height=34,
                    callback=self._on_export_clicked,
                )
                self._apply_item_theme(export_btn, "studio_theme_ghost")
                self._set_disabled_look("btn_export_result", True)
                # The blocker is spelled out on the button that is greyed out,
                # not in a sentence three rows above it.
                self._add_tip(export_btn, "全部检查通过后才可导出", tag="export_gate_tip")
            with self._section("回放与时间轴", "sect_replay", open_it=False):
                # The sentence that used to sit here ("回放只用于观察…") is the
                # section's own explanation, so it is the section's tooltip in
                # spirit: it never changes and it costs a row every time.
                dpg.add_text(
                    "回放不影响导出判定：门禁通过与否只看检查清单。",
                    color=studio_ui.PALETTE["text_muted"],
                    wrap=self._wrap(),
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="» / ‖", tag="btn_sim_play", callback=self._on_sim_play
                    )
                    dpg.add_button(
                        label="»| 下一站", tag="btn_sim_next", callback=self._on_sim_next
                    )
                    dpg.add_button(
                        label="单帧 »", tag="btn_sim_step", callback=self._on_sim_step
                    )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="|« 上一站", tag="btn_sim_prev", callback=self._on_sim_prev
                    )
                    dpg.add_button(
                        label="单帧 «",
                        tag="btn_sim_step_back",
                        callback=self._on_sim_step_back,
                    )
                    dpg.add_button(
                        label="■ 停止", tag="btn_sim_stop", callback=self._on_sim_stop
                    )
                dpg.add_slider_float(
                    label="时间轴",
                    tag="sim_timeline",
                    default_value=0.0,
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                    width=self._wrap(),
                    callback=self._on_sim_seek,
                )
                dpg.add_combo(
                    label="倍速",
                    tag="combo_sim_speed",
                    items=["0.25×", "0.5×", "1×", "2×", "4×"],
                    default_value="1×",
                    width=140,
                    callback=self._on_sim_speed,
                )
                dpg.add_combo(
                    label="视角",
                    tag="combo_sim_view",
                    items=["自由", "跟随 Scanner", "顶视", "正视"],
                    default_value="自由",
                    width=140,
                    callback=self._on_sim_view,
                )
                dpg.add_checkbox(
                    label="循环播放", tag="chk_sim_loop", callback=self._on_sim_loop
                )

    # -- callbacks (queue only) -------------------------------------------
    def _vm_queue(self, *actions: Tuple[str, Dict[str, Any]]) -> None:
        pending = list(getattr(self, "_vm_pending", None) or ())
        pending.extend(actions)
        self._vm_pending = pending

    def _vm_queue_sim(self, command: str, value: Any = None) -> None:
        kwargs: Dict[str, Any] = {"command": command}
        if value is not None:
            kwargs["value"] = value
        self._vm_queue(("simulation", kwargs))

    def _vm_queue_change(self, kind: str) -> bool:
        """Queues the dirty flag of one ribbon parameter change, if semantic."""
        entry = DIRTY_KIND_DOMAINS.get(str(kind))
        if entry is None:
            return False
        domain, path = entry
        self._vm_queue(("mark_dirty", {"domain": domain, "path": path}))
        return True

    def _on_sim_play(self) -> None:
        self._vm_queue_sim("toggle")

    def _on_sim_step(self) -> None:
        self._vm_queue_sim("step_forward")

    def _on_sim_step_back(self) -> None:
        self._vm_queue_sim("step_backward")

    def _on_sim_next(self) -> None:
        self._vm_queue_sim("step_waypoint_forward")

    def _on_sim_prev(self) -> None:
        self._vm_queue_sim("step_waypoint_backward")

    def _on_sim_stop(self) -> None:
        self._vm_queue_sim("stop")

    def _on_sim_seek(self, _sender: Any = None, value: Any = 0.0) -> None:
        try:
            fraction = float(value)
        except (TypeError, ValueError):
            return
        # Lease: the pump must not fight the drag by writing the slider back.
        self._vm_scrub_until = time.monotonic() + SCRUB_LEASE_S
        self._vm_queue_sim("seek_fraction", fraction)

    def _on_sim_speed(self, _sender: Any = None, value: Any = "1×") -> None:
        try:
            speed = float(str(value).replace("×", "").strip())
        except (TypeError, ValueError):
            return
        self._vm_queue_sim("speed", speed)

    def _on_sim_view(self, _sender: Any = None, value: Any = "自由") -> None:
        modes = {
            "自由": "free",
            "跟随 Scanner": "follow_scanner",
            "顶视": "top",
            "正视": "front",
        }
        mode = modes.get(str(value), "free")
        self._vm_queue_sim("view_mode", mode)

    def _on_sim_loop(self, _sender: Any = None, value: Any = False) -> None:
        self._vm_queue_sim("loop", bool(value))

    def _on_export_clicked(self) -> None:
        """Refuses on the UI pre-check; a permitted export is queued for the host."""
        view_model = getattr(self, "view_model", None)
        if view_model is None:
            self._status_hint = "导出不可用：视图模型未接入"
            self._refresh_labels()
            return
        if not view_model.export_enabled():
            reasons = "、".join(view_model.export_block_reasons()) or "未通过门禁"
            self._status_hint = f"导出已阻止：{reasons}"
            self._vm_queue(("export_attempt", {}))
            self._refresh_labels()
            return
        self._vm_queue(("export_attempt", {}))
        self._status_hint = "导出已放行（由 CLI/报告流程写出产物）"
        self._refresh_labels()

    # -- pump --------------------------------------------------------------
    def _pump_view_model(self) -> None:
        """Applies the queue, advances playback and repaints the panel."""
        view_model = getattr(self, "view_model", None)
        if view_model is None:
            return
        pending = getattr(self, "_vm_pending", None)
        if pending:
            self._vm_pending = None
            for action, kwargs in pending:
                accepted = self._vm_apply(action, kwargs)
                if action == "plan_applied" and accepted:
                    apply_committed = getattr(self, "_apply_committed_replan", None)
                    if apply_committed is not None:
                        apply_committed(kwargs.get("payload") or {})
        state = getattr(view_model, "simulation", None)
        if state is not None and state.playing:
            now = time.monotonic()
            last = getattr(self, "_vm_last_tick", 0.0) or now
            self._vm_last_tick = now
            dt = max(0.0, min(0.1, now - last))
            if dt > 0.0:
                self._vm_apply("simulation", {"command": "advance", "value": dt})
        else:
            self._vm_last_tick = time.monotonic()
        hud = view_model.hud()
        self._vm_last_hud = hud
        self._sync_simulation_pose(hud)
        self._sync_view_widgets(hud)

    def _vm_apply(self, action: str, kwargs: Mapping[str, Any]) -> bool:
        view_model = getattr(self, "view_model", None)
        if view_model is None:
            return False
        try:
            return bool(view_model.dispatch(action, **dict(kwargs)))
        except Exception as exc:  # a rejected action must not close the viewer
            self._status_hint = f"{action} 被拒绝：{type(exc).__name__}: {exc}"
            return False

    def _sync_simulation_pose(self, hud: Mapping[str, Any]) -> None:
        """Renders the selected immutable timeline frame.

        A timeline frame is a time sample, not a measurement-station index. The
        legacy station fallback is retained only for payloads with no native
        timeline at all.
        """
        cursor = hud.get("timeline_cursor")
        if not cursor or getattr(self, "_capture_view_active", False):
            return
        frame = cursor.get("frame")
        if isinstance(frame, Mapping):
            index = int(cursor.get("frame_index", 0))
            count = int(cursor.get("frame_count", 0))
            key = (index, count, cursor.get("timeline_digest"))
            if key == getattr(self, "_vm_cursor_key", None):
                return
            self._vm_cursor_key = key
            self._timeline_frame = frame
            q_values = frame.get("q_rad")
            kin = getattr(self, "_robot_kin", None)
            if kin is not None and isinstance(q_values, Sequence) and len(q_values) == kin.dof:
                self.state.joint_angles = [float(value) for value in q_values]
                sync = getattr(self, "_sync_kinematics", None)
                if sync is not None:
                    sync(sync_sliders=True)
            self._scene_dirty = True
            queue = getattr(self, "_queue_previews", None)
            if queue is not None:
                queue()
            return

        # Compatibility-only path for old payloads without a native timeline.
        index = int(cursor.get("frame_index", 0))
        count = int(cursor.get("frame_count", 0))
        if count <= 1 or not 0 <= index < max(1, self.state.station_count):
            return
        key = (index, count)
        if key == getattr(self, "_vm_cursor_key", None):
            return
        if index == getattr(self.state, "station_index", -1):
            self._vm_cursor_key = key
            return
        self._vm_cursor_key = key
        self._apply({"kind": "station_index", "value": index})

    def _sync_view_widgets(self, hud: Mapping[str, Any]) -> None:
        dpg = self.dpg
        set_value = getattr(dpg, "set_value", None)
        if set_value is None:
            return
        banner = hud.get("banner") or {}
        gate = hud.get("export_gate") or {}
        controls = hud.get("simulation_controls") or {}
        cursor = hud.get("timeline_cursor") or {}

        headline = f"规划状态：{banner.get('text', '—')}"
        self._vm_set_text("vm_banner", headline, banner.get("severity"))
        # One line, bottom-left, always present: the same authoritative text
        # from the view model, cut to a status-sized headline.
        self._vm_set_text(
            "status_banner_echo",
            headline[: studio_ui.BANNER_ECHO_MAX],
            banner.get("severity"),
        )
        severity = banner.get("severity")
        self._vm_set_text(
            "vm_banner_icon", str(_STATUS_GLYPHS.get(str(severity), "●")), severity
        )
        next_action = banner.get("next_action") or {}
        self._set_banner_action(
            str(next_action.get("label") or "下一步"),
            bool(next_action.get("command")),
        )
        detail = list(banner.get("detail") or [])
        reasons = list(gate.get("blocking_reasons") or [])
        if reasons:
            detail.append("导出阻断：" + "、".join(reasons))
        if next_action.get("label"):
            detail.append("下一步：" + str(next_action["label"]))
        self._vm_set_text("vm_banner_detail", "；".join(detail), None)
        self._vm_set_text(
            "vm_banner_evidence",
            _format_evidence(banner.get("evidence") or {}),
            None,
        )
        self._set_disabled_look("btn_export", not bool(gate.get("allowed")))
        configure = getattr(dpg, "configure_item", None)
        if configure is not None and self._has_item("btn_sim_play"):
            try:
                configure(
                    "btn_sim_play", label="‖ 暂停" if controls.get("playing") else "» 播放"
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        basis = _TIME_BASIS_LABELS.get(str(controls.get("time_basis")), "不可用")
        # Bare value: the card's label column already prints "时间基准".
        self._vm_set_text("sim_time_basis", basis, None)
        available = bool(controls.get("available"))
        now = time.monotonic()
        if available and now >= getattr(self, "_vm_scrub_until", 0.0):
            set_value("sim_timeline", float(cursor.get("progress_fraction", 0.0)))
        if available:
            label = cursor.get("waypoint_label") or "—"
            text = (
                f"站点 {label} · 帧 {int(cursor.get('frame_index', 0)) + 1}/"
                f"{int(cursor.get('frame_count', 0))} · "
                f"t={float(cursor.get('time_s', 0.0)):.3f}s"
                f"（共 {float(controls.get('total_time_s', 0.0)):.3f}）"
                f" · {float(controls.get('speed', 1.0)):g}×"
            )
        else:
            text = "时间轴不可用：当前视图中没有测量站点"
        self._vm_set_text("sim_readout", text, None)
        gate_text = "" if gate.get("allowed") else "导出保持关闭：" + "、".join(reasons)
        self._vm_set_text("sim_gate_reasons", gate_text, None)

    def _set_banner_action(self, label: str, enabled: bool) -> None:
        """Labels the primary action and greys it out when it cannot run."""
        if not self._has_item("btn_banner_action"):
            return
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        cache = getattr(self, "_vm_action_cache", None)
        if cache is None:
            cache = self._vm_action_cache = {}
        key = (str(label), bool(enabled))
        if cache.get("btn_banner_action") != key:
            cache["btn_banner_action"] = key
            try:
                configure("btn_banner_action", label=str(label))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._set_disabled_look("btn_banner_action", not bool(enabled))

    def _vm_set_text(self, tag: str, text: str, severity: Optional[str]) -> None:
        if not self._has_item(tag):
            return
        dpg = self.dpg
        cache = getattr(self, "_vm_text_cache", None)
        if cache is None:
            cache = self._vm_text_cache = {}
        if cache.get(tag) == text:
            return
        cache[tag] = text
        if tag == "status_banner_echo":
            # The echo sits in a measured, right-aligned row; a longer state
            # must re-settle the spacer or it will push the hint off-screen.
            sync_row = getattr(self, "_sync_status_row", None)
            if sync_row is not None:
                sync_row()
        try:
            dpg.set_value(tag, text)
        except Exception:  # pragma: no cover - depends on DPG build
            return
        if tag in _BANNER_ROWS:
            # These rows are fixed chrome above the 3D body: a message that
            # wraps to one more line changes the vertical budget, and only a
            # layout pass moves the body up.  Without this the extra line is
            # paid for by the status bar, which DearPyGui clips silently.
            self._layout_dirty = True
        if severity is not None:
            color = BANNER_COLORS.get(str(severity))
            configure = getattr(dpg, "configure_item", None)
            if color is not None and configure is not None:
                try:
                    configure(tag, color=[float(channel) for channel in color])
                except Exception:  # pragma: no cover - older DPG builds
                    pass

    # -- snapshot ----------------------------------------------------------
    def view_model_snapshot(self) -> Optional[Dict[str, Any]]:
        view_model = getattr(self, "view_model", None)
        if view_model is None:
            return None
        return view_model.to_dict()
