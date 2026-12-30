# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T70 -- top Ribbon menu and teach-pendant pointer ownership.

Two field reports drive these contracts:

* the top chrome should be a real Ribbon (task tabs over grouped, captioned
  commands) instead of one flat toolbar row plus dropdown menus;
* dragging a joint-angle slider in the floating pendant must never orbit,
  pan, zoom or pick the 3D picture behind the card -- including when the
  drag leaves the card rectangle.

The pendant hit box is reconstructed from DPG state because DPG 2.3.1 has no
``rect_min`` for child windows.  Only window ancestors contribute their pos:
a plain layout group's pos is already folded into its child's coordinate
space, so summing it shifted the hit rectangle off the real card (the root
cause of "slider drags also rotate the preview").
"""

from __future__ import annotations

import inspect
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import studio_gui, studio_ribbon_qt, studio_state, studio_ui  # noqa: E402
from test_t17_studio_layout import _RichDpg, _workspace  # noqa: E402
from test_uiux_joint_dock_corner import _attach_geometry  # noqa: E402


# ---------------------------------------------------------------------------
# Ribbon data model
# ---------------------------------------------------------------------------
def test_ribbon_pages_cover_the_task_tabs_with_unique_grouped_controls():
    pages = studio_ui.RIBBON_PAGES
    assert [page.key for page in pages] == list(studio_ui.RIBBON_KEYS)
    assert len(pages) >= 6
    assert {"file", "workflow", "assembly", "view", "plan", "tools"} <= set(
        studio_ui.RIBBON_KEYS
    )
    tags: list[str] = []
    for page in pages:
        assert page.label and page.groups
        for group in page.groups:
            assert group.caption and group.items
            for item in group.items:
                assert item.kind in ("button", "check", "slider", "status")
                assert item.tag and item.label
                assert item.command
                tags.append(item.tag)
    assert len(tags) == len(set(tags)), "Ribbon tags must be unique"
    catalog = {
        item.tag: item
        for page in pages
        for group in page.groups
        for item in group.items
    }
    assert catalog["btn_tb_import"].command == "import_part"
    assert catalog["btn_tb_view_iso"].command == "preset:iso"
    assert catalog["btn_tb_view_top"].command == "preset:top"
    assert catalog["btn_tb_view_front"].command == "preset:front"
    assert catalog["btn_tb_replan"].command == "replan"
    assert catalog["btn_tb_replan"].theme == "studio_theme_primary"
    assert catalog["chk_marker_ids_toolbar"].kind == "check"
    assert catalog["chk_ribbon_external_axes"].kind == "check"
    # Workflow page: step toggles as checks, readiness lamps as read-only
    # status labels (never clickable commands).
    assert catalog["btn_ribbon_wf_setup"].kind == "check"
    assert catalog["btn_ribbon_wf_capture"].command == "wf:capture"
    lamp = catalog["ribbon_lamp_arm"]
    assert lamp.kind == "status" and lamp.command == "noop"
    # Interaction tools and sensor previews live on the view page as checks.
    assert catalog["chk_ribbon_tool_select"].kind == "check"
    assert catalog["chk_ribbon_tool_rotate"].command == "gizmo_rotate"
    assert catalog["chk_ribbon_view_tracker_left"].command == "view:tracker_left"
    assert catalog["btn_ribbon_views_all"].command == "views:all"
    # Playback page: a discrete speed gear slider next to play/prev/next.
    speed = catalog["slider_ribbon_speed"]
    assert speed.kind == "slider"
    assert speed.command == "playback_speed"
    assert (speed.minimum, speed.maximum, speed.step) == (0.25, 4.0, 0.25)
    assert speed.tag in {
        item.tag
        for group in studio_ui.ribbon_page("plan").groups
        for item in group.items
    }


def test_ribbon_command_tokens_are_known_and_noop_is_not_a_command():
    commands = studio_ui.ribbon_commands()
    assert "noop" not in commands
    assert "import_part" in commands and "replan" in commands
    assert "preset:iso" in commands and "help" in commands
    assert len(commands) == len(set(commands))


# ---------------------------------------------------------------------------
# Ribbon shell (pyqtribbon) and workspace command plumbing
# ---------------------------------------------------------------------------
def _ribbon_workspace(monkeypatch):
    monkeypatch.delenv("INSPECT_STUDIO_RIBBON_TAB", raising=False)
    ws = _workspace()
    ws.dpg = _RichDpg()
    ws._preset_calls = []
    ws._preset = ws._preset_calls.append
    ws._pending_commands = []
    ws._pending_keys = []
    return ws


class _RecordingShell:
    def __init__(self):
        self.selections = []

    def select_tab(self, key, emit=False):
        self.selections.append((key, emit))
        return True


class _FakeSignal:
    def __init__(self):
        self.emitted = []

    def emit(self, *args):
        self.emitted.append(args)


class _EmitHost:
    def __init__(self):
        self.command = _FakeSignal()


def test_ribbon_items_carry_icons_and_open_source_shell_renders_them():
    for page in studio_ui.RIBBON_PAGES:
        for group in page.groups:
            for item in group.items:
                if item.kind == "status":
                    # Readiness lamps are coloured QLabels with a status
                    # glyph set at runtime, not icon-bearing buttons.
                    assert item.command == "noop"
                    continue
                assert item.icon, f"{item.tag} lost its icon"
                assert item.size in ("large", "small"), item.tag
                # Labels are plain words; the icon is a real glyph, not text
                # decoration baked into the caption.
                assert not any(
                    ch in item.label for ch in "▶⏸»‖●✎⚙…"
                ), f"{item.tag} label has a leftover glyph: {item.label}"
    # The Ribbon is the ready-made pyqtribbon widget (FreeCAD's RibbonBar),
    # not a hand-painted frame, and it reads the pure data spec directly.
    ribbon_src = (
        Path(__file__).resolve().parents[1] / "sim" / "studio_ribbon_qt.py"
    ).read_text(encoding="utf-8")
    assert "from pyqtribbon import RibbonBar" in ribbon_src
    assert "studio_ui.RIBBON_PAGES" in ribbon_src
    for call in (
        "setRibbonHeight",
        "setMenuBar",
        "addCategory",
        "addPanel",
        "addLargeButton",
        "addSmallButton",
        "addLargeToggleButton",
    ):
        assert call in ribbon_src, f"Ribbon shell stopped using {call}"
    # Dark theme matches the DPG workspace: same app/panel hex values.
    assert 'BG_APP = "#0b0e11"' in ribbon_src
    assert 'BG_PANEL = "#15191e"' in ribbon_src
    assert "RibbonTabBar::tab:selected" in ribbon_src


def test_ribbon_command_callbacks_take_no_arguments_and_emit_the_token():
    host = _EmitHost()
    for token in ("import_part", "replan", "preset:top"):
        callback = studio_ribbon_qt.StudioRibbonShell._emit_command(host, token)
        parameters = inspect.signature(callback).parameters.values()
        assert not any(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in parameters
        ), f"{token} callback must be zero-arg"
        callback()
    assert host.command.emitted == [
        ("import_part",),
        ("replan",),
        ("preset:top",),
    ]
    # A placeholder token never becomes a command.
    studio_ribbon_qt.StudioRibbonShell._emit_command(host, "noop")()
    assert len(host.command.emitted) == 3


def test_ribbon_slider_tokens_apply_playback_speed():
    ws = object.__new__(studio_gui._StudioWorkspace)
    applied: list = []
    ws._apply = lambda action: applied.append(dict(action))
    ws._pending_keys = []
    ws._pending_commands = ["ribbon_slider:playback_speed:2.0000"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert applied == [{"kind": "playback_speed", "value": 2.0}]

    ws._pending_commands = ["ribbon_slider:playback_speed:0.5000"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert applied[-1] == {"kind": "playback_speed", "value": 0.5}

    # Malformed values and unknown slider tokens are ignored.
    ws._pending_commands = [
        "ribbon_slider:playback_speed:fast",
        "ribbon_slider:bogus:1.0",
    ]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert len(applied) == 2


def test_ribbon_sync_mirrors_playback_speed_into_the_slider():
    class _Shell:
        def __init__(self):
            self.states = None

        def set_item_states(self, states):
            self.states = dict(states)

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.state.playback_speed = 1.75
    ws._ribbon_shell = _Shell()
    ws._replan_future = None
    ws._playing = False
    ws._joint_dock_open = True
    studio_gui._StudioWorkspace._sync_ribbon_state(ws)
    assert ws._ribbon_shell.states["slider_ribbon_speed"]["value"] == 1.75


def test_ribbon_checkbox_tokens_apply_the_matching_display_flag():
    ws = object.__new__(studio_gui._StudioWorkspace)
    applied = []
    ws._apply = lambda action: applied.append(dict(action))
    ws._pending_keys = []
    ws._pending_commands = ["ribbon_check:marker_ids:0"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert applied == [{"kind": "marker_ids", "value": False}]

    ws._pending_commands = ["ribbon_check:external_show_axes:1"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert applied[-1] == {"kind": "external_show_axes", "value": True}

    # Unknown check tokens are ignored.
    studio_gui._StudioWorkspace._apply_ribbon_check(ws, "bogus", True)
    assert len(applied) == 2


def test_ribbon_tab_switch_updates_the_active_page_and_shell(monkeypatch):
    ws = _ribbon_workspace(monkeypatch)
    ws._refresh_labels = lambda: None
    shell = _RecordingShell()
    ws._ribbon_shell = shell

    ws._pending_commands = ["ribbon_tab:view"]
    ws._pump_commands()
    assert ws._active_ribbon_tab == "view"
    assert shell.selections == [("view", False)]
    assert ws._status_hint == "Ribbon：视图"

    # An unknown key is ignored instead of leaving no page active.
    ws._set_ribbon_tab("does-not-exist", hint=False)
    assert ws._active_ribbon_tab == "view"
    assert shell.selections == [("view", False)]


def test_deep_link_env_selects_the_startup_ribbon_page(monkeypatch):
    monkeypatch.setenv("INSPECT_STUDIO_RIBBON_TAB", "plan")
    ws = _workspace()
    ws.dpg = _RichDpg()
    ws._build_toolbar()
    assert ws._active_ribbon_tab == "plan"

    # An unknown deep link falls back to the everyday page.
    monkeypatch.setenv("INSPECT_STUDIO_RIBBON_TAB", "no-such-tab")
    ws2 = _workspace()
    ws2.dpg = _RichDpg()
    ws2._build_toolbar()
    assert ws2._active_ribbon_tab == studio_ui.RIBBON_KEYS[0]

    # An already resolved tab (e.g. from the shell) wins over the env var.
    monkeypatch.setenv("INSPECT_STUDIO_RIBBON_TAB", "plan")
    ws3 = _workspace()
    ws3.dpg = _RichDpg()
    ws3._active_ribbon_tab = "view"
    ws3._build_toolbar()
    assert ws3._active_ribbon_tab == "view"


# ---------------------------------------------------------------------------
# Ribbon command dispatcher
# ---------------------------------------------------------------------------
def test_every_ribbon_command_token_is_dispatched_from_pump():
    ws = object.__new__(studio_gui._StudioWorkspace)
    calls: list = []

    def record(name):
        def handler(*args, **_kwargs):
            calls.append((name, args))
        return handler

    direct = {
        "import_part": "_on_import_part",
        "import_plan": "_on_import_plan",
        "export": "_on_export_clicked",
        "plan_video": "_on_generate_plan_video",
        "play_video": "_on_play_plan_video",
        "error_report": "_on_export_error_report",
        "figure_dir": "_on_open_figure_dir",
        "import_urdf": "_on_import_urdf",
        "load_demo_urdf": "_on_load_demo_urdf",
        "import_turntable": "_on_import_turntable",
        "import_linear_axis": "_on_import_linear_axis",
        "import_fixture": "_on_import_fixture",
        "all_layers": "_on_show_all_layers",
        "replan": "_request_replan",
        "play": "_toggle_playback",
        "joint_home": "_on_joint_home",
        "joint_random": "_on_joint_random",
        "joint_dock_toggle": "_toggle_joint_dock",
        "console": "_toggle_console",
        "errors": "_toggle_error_drawer",
        "help": "_show_help",
        "infofield": "_toggle_infofield_window",
    }
    extra_expected = {
        "reset_view": (["_ensure_3d_scene", "_on_reset_view"], ()),
        "prev_station": (["_apply"], ({"kind": "station", "value": -1},)),
        "next_station": (["_apply"], ({"kind": "station", "value": 1},)),
        "capture_tab": (["_open_tab"], ("取图",)),
        "side_tree": (["_toggle_side"], ("tree",)),
        "side_panel": (["_toggle_side"], ("panel",)),
        "views:all": (["_apply_preview_group"], ("all",)),
        "views:none": (["_apply_preview_group"], ("none",)),
        "focus_selection": (["_run_rail_command"], ("focus_selection",)),
        "tree_expand_all": (
            ["_set_all_tree_groups", "_refresh_labels"],
            (True,),
        ),
        "tree_collapse_all": (
            ["_set_all_tree_groups", "_refresh_labels"],
            (False,),
        ),
        "figure:scene": (["_on_export_figures"], ("scene",)),
        "figure:feature": (["_on_export_figures"], ("feature",)),
        "figure:compare": (["_on_export_figures"], ("compare",)),
        "figure:observability": (["_on_export_figures"], ("observability",)),
        "figure:schematic": (["_on_export_figures"], ("schematic",)),
        "figure:all": (["_on_export_figures"], ("all",)),
    }
    methods = set(direct.values()) | {
        "_ensure_3d_scene", "_on_reset_view", "_apply", "_open_tab",
        "_toggle_side", "_apply_preview_group", "_run_rail_command",
        "_set_all_tree_groups", "_refresh_labels",
    }

    def expected_for(token):
        if token.startswith("preset:"):
            return ["_preset"], (token.split(":", 1)[1],)
        if token in direct:
            return [direct[token]], ()
        return extra_expected[token]

    for token in studio_ui.ribbon_commands():
        methods_for_token, _ = expected_for(token)
        methods.update(methods_for_token)
    for method_name in methods:
        setattr(ws, method_name, record(method_name))

    for token in studio_ui.ribbon_commands():
        calls.clear()
        ws._run_ribbon_command(token)
        names, args_prefix = expected_for(token)
        assert [name for name, _ in calls] == names, (token, calls)
        if args_prefix:
            assert calls[0][1][: len(args_prefix)] == args_prefix, (
                token,
                calls,
            )


def test_pump_commands_routes_ribbon_tokens():
    ws = object.__new__(studio_gui._StudioWorkspace)
    seen = []
    ws._pending_commands = ["ribbon:replan", "ribbon_tab:assembly"]
    ws._pending_keys = []
    ws._request_replan = lambda: seen.append("replan")
    ws._set_ribbon_tab = lambda key, **kw: seen.append(("tab", key))
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert seen == ["replan", ("tab", "assembly")]


# ---------------------------------------------------------------------------
# Child-window hit geometry: skip layout groups, keep window ancestors
# ---------------------------------------------------------------------------
class _TypedGeometryDpg:
    """Mimics DPG 2.3.1 child-window geometry including item types."""

    _POS = {
        # studio_main is viewport absolute; scene_panel/dock are relative to
        # the enclosing window's position (body_row is a plain layout group).
        "studio_main": (0.0, 78.0),
        "body_row": (8.0, 40.0),
        "scene_panel": (8.0, 40.0),
        "joint_dock": (600.0, 380.0),
    }
    _TYPES = {
        "studio_main": "mvAppItemType::mvWindowAppItem",
        "body_row": "mvAppItemType::mvGroup",
        "scene_panel": "mvAppItemType::mvChildWindow",
        "joint_dock": "mvAppItemType::mvChildWindow",
    }
    _PARENTS = {
        "joint_dock": "scene_panel",
        "scene_panel": "body_row",
        "body_row": "studio_main",
        "studio_main": None,
    }
    _SIZES = {
        "joint_dock": (300.0, 200.0),
        "scene_panel": (800.0, 600.0),
        "studio_main": (1000.0, 800.0),
    }

    def get_item_pos(self, tag):
        return self._POS[tag]

    def get_item_rect_size(self, tag):
        return self._SIZES[tag]

    def get_item_parent(self, tag):
        return self._PARENTS.get(tag)

    def get_item_type(self, tag):
        return self._TYPES.get(tag, "")

    def does_item_exist(self, tag):
        return tag in self._POS

    def is_item_visible(self, tag):
        return tag == "joint_dock"


def test_viewport_rect_skips_layout_groups_on_the_parent_chain():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _TypedGeometryDpg()
    # Correct viewport origin: studio_main (0,78) + scene_panel (8,40) +
    # joint_dock (600,380) = (608, 498).  Summing body_row as well would give
    # (616, 538) -- shifted 8 right and 40 down, off the visible card.
    assert ws._item_viewport_rect("joint_dock") == (
        608.0,
        498.0,
        300.0,
        200.0,
    )
    assert ws._joint_dock_at(700.0, 520.0) is True
    assert ws._joint_dock_at(700.0, 720.0) is False  # inside old shifted box only
    assert ws._joint_dock_at(700.0, 490.0) is False  # above the card


# ---------------------------------------------------------------------------
# Teach-pendant drag must never leak into camera / pick
# ---------------------------------------------------------------------------
def _drag_ws():
    ws = _attach_geometry(_workspace())
    ws._pointer = lambda: (760.0, 600.0)  # inside joint_dock
    ws._preview_popout_at = lambda x, y: None
    ws._preview_at = lambda x, y: None
    ws._canvas_overlay_at = lambda x, y: False
    ws._canvas_is_frozen = lambda: False
    ws._yaw, ws._pitch = -0.85, 0.42
    ws._center = studio_gui._CENTER.copy()
    ws._camera_drag_active = False
    ws._camera_pan_mode = False
    ws._ui_gesture = False
    ws._drag_pos = None
    ws._press_pos = None
    ws._gizmo_drag = None
    ws._pick_pending = False
    ws._mouse_left_down = False
    ws._mouse_middle_down = False
    ws._scene_dirty = False
    ws._joint_control_until = 0.0
    ws._mark_interacting = lambda: None
    ws._pan_camera = lambda *a: pytest.fail("pendant drag must not pan")
    ws._ensure_3d_scene = lambda: pytest.fail("pendant drag must not touch scene")
    ws._gizmo_drag_begin = lambda pixel: pytest.fail(
        "pendant drag must not grab a gizmo"
    )
    ws._canvas_pixel = lambda x, y: None
    return ws


def test_pendant_slider_drag_leaving_the_card_never_orbits():
    ws = _drag_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()  # press edge on the card
    assert ws._ui_gesture is True
    assert ws._camera_drag_active is False

    # Pointer slides out of the card and over the 3D picture while held.
    ws._pointer = lambda: (300.0, 500.0)
    ws._mouse_move_pending = True
    ws._pump_drag()
    assert (ws._yaw, ws._pitch) == (-0.85, 0.42)
    assert ws._camera_drag_active is False
    assert ws._scene_dirty is False

    # Releasing off the card still must not become a scene pick.
    ws._on_mouse_release()
    assert ws._pick_pending is False
    ws._apply = lambda *a, **k: pytest.fail("pendant release must not pick")
    ws._pump_pick()


def test_wheel_over_the_pendant_and_slider_edit_stamp_never_zoom():
    ws = _drag_ws()
    ws._distance = 2250.0
    ws._mark_interacting = lambda: pytest.fail("pendant wheel must not arm camera")
    ws._pointer = lambda: (760.0, 600.0)
    ws._wheel_request = 2.0
    ws._pump_wheel()
    assert ws._distance == 2250.0

    # A slider callback stamps the gesture; an immediate wheel over the
    # canvas is consumed rather than leaking one notch into zoom.
    ws._joint_control_until = time.monotonic() + 0.45
    ws._pointer = lambda: (300.0, 500.0)
    ws._wheel_request = 2.0
    ws._pump_wheel()
    assert ws._distance == 2250.0
    assert ws._joint_control_until == 0.0

    # The next wheel on the canvas zooms again normally.
    ws._mark_interacting = lambda: None
    ws._wheel_request = 2.0
    ws._pump_wheel()
    assert ws._distance < 2250.0


def test_slider_edit_stamp_claims_a_drag_without_an_anchor_frame():
    ws = _drag_ws()
    ws._pointer = lambda: (300.0, 500.0)  # already off the card
    ws._drag_pos = (330.0, 500.0)
    ws._mouse_left_down = True
    ws._mouse_move_pending = True
    ws._joint_control_until = time.monotonic() + 0.45
    ws._pump_drag()
    assert (ws._yaw, ws._pitch) == (-0.85, 0.42)
    assert ws._ui_gesture is True
    assert ws._scene_dirty is False


def test_ordinary_canvas_drag_still_orbits():
    ws = _drag_ws()
    ws._ensure_3d_scene = lambda: None
    ws._pointer = lambda: (300.0, 500.0)  # inside the 3D picture, off the card
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()
    assert ws._camera_drag_active is True
    ws._pointer = lambda: (360.0, 520.0)
    ws._mouse_move_pending = True
    ws._pump_drag()
    assert ws._yaw < -0.85
    assert ws._pitch > 0.42
    assert ws._scene_dirty is True


def test_joint_edit_callback_stamps_and_applies_radians():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._joint_control_until = 0.0
    actions = []
    ws._apply = lambda action: actions.append(dict(action))
    ws._on_joint_edit(2, 90.0)
    assert ws._joint_control_until > time.monotonic()
    assert actions == [
        {"kind": "joint", "index": 2, "value": pytest.approx(1.57079632679)}
    ]


def test_ribbon_check_tokens_with_colons_route_to_their_handlers():
    ws = object.__new__(studio_gui._StudioWorkspace)
    applied: list = []
    steps: list = []
    rails: list = []
    ws._apply = lambda action: applied.append(dict(action))
    ws._apply_workflow_step = lambda step_id: steps.append(step_id)
    ws._run_rail_command = lambda command: rails.append(command)
    ws._refresh_labels = lambda: None
    ws._pending_commands = []
    ws._pending_keys = []

    ws._pending_commands = ["ribbon_check:view:tracker_left:1"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert applied[-1] == {
        "kind": "view", "name": "tracker_left", "value": True,
    }

    ws._pending_commands = ["ribbon_check:view:tracker_left:0"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert applied[-1] == {
        "kind": "view", "name": "tracker_left", "value": False,
    }

    ws._pending_commands = ["ribbon_check:wf:part:1"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert steps == ["part"]

    ws._pending_commands = ["ribbon_check:gizmo_rotate:1"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert rails == ["gizmo_rotate"]

    # Unchecking the active tool must not disarm it: the exclusive group
    # keeps the tool armed and the next sync re-checks the button.
    ws._pending_commands = ["ribbon_check:gizmo_rotate:0"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert rails == ["gizmo_rotate"]


def test_ribbon_shell_renders_status_labels_and_mirrors_states(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    if not studio_ribbon_qt.available():
        pytest.skip("PySide6/pyqtribbon not installed")
    app = studio_ribbon_qt.ensure_app()
    shell = studio_ribbon_qt.StudioRibbonShell(initial_tab="workflow")
    try:
        assert set(shell._labels) == {
            f"ribbon_lamp_{key}" for key, _label in studio_ui.WORKFLOW_LAMPS
        }
        emitted: list = []
        shell.checkToggled.connect(
            lambda token, checked: emitted.append((token, checked))
        )
        shell.set_item_states(
            {
                "chk_ribbon_tool_rotate": {"checked": True},
                "chk_ribbon_view_tracker_left": {"checked": True},
                "ribbon_lamp_arm": {"text": "\u25cf 机械臂", "tone": "ok"},
                "btn_tb_play": {"text": "暂停", "icon": "pause"},
                "missing_tag": {"checked": True},
            }
        )
        assert shell._checks["chk_ribbon_tool_rotate"].isChecked() is True
        assert shell._checks["chk_ribbon_view_tracker_left"].isChecked() is True
        label = shell._labels["ribbon_lamp_arm"]
        assert label.text() == "\u25cf 机械臂"
        assert studio_ribbon_qt.TONE_COLORS["ok"] in label.styleSheet()
        assert shell._widgets["btn_tb_play"].text() == "暂停"
        # Programmatic state sync must never echo a command back to the pump.
        assert emitted == []
    finally:
        shell.close()
        app.processEvents()


def test_ribbon_shell_slider_gears_and_state_mirror(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    if not studio_ribbon_qt.available():
        pytest.skip("PySide6/pyqtribbon not installed")
    app = studio_ribbon_qt.ensure_app()
    shell = studio_ribbon_qt.StudioRibbonShell(initial_tab="plan")
    try:
        slider = shell._sliders["slider_ribbon_speed"]
        assert shell._widgets["slider_ribbon_speed"] is slider
        # 0.25x..4.00x in 0.25x detents: 16 positions, neutral 1.00x is index 3.
        assert (slider.minimum(), slider.maximum()) == (0, 15)
        assert slider.value() == 3
        caption, _label = shell._slider_captions["slider_ribbon_speed"]
        assert caption.text() == "速度 1.00×"

        emitted: list = []
        shell.sliderChanged.connect(lambda token, value: emitted.append((token, value)))
        # Programmatic sync moves the handle without echoing a command.
        shell.set_item_states({"slider_ribbon_speed": {"value": 2.0}})
        assert slider.value() == 7
        assert caption.text() == "速度 2.00×"
        assert emitted == []

        # A user drag emits the computed multiplier, not the raw index.
        slider.setValue(0)
        assert emitted[-1] == ("playback_speed", 0.25)
        slider.setValue(15)
        assert emitted[-1] == ("playback_speed", 4.0)
    finally:
        shell.close()
        app.processEvents()
