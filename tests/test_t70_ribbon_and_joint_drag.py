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

from sim import studio_gui, studio_state, studio_ui  # noqa: E402
from test_t17_studio_layout import _RichDpg, _workspace  # noqa: E402
from test_uiux_joint_dock_corner import _attach_geometry  # noqa: E402


# ---------------------------------------------------------------------------
# Ribbon data model
# ---------------------------------------------------------------------------
def test_ribbon_pages_cover_the_task_tabs_with_unique_grouped_controls():
    pages = studio_ui.RIBBON_PAGES
    assert [page.key for page in pages] == list(studio_ui.RIBBON_KEYS)
    assert len(pages) >= 5
    assert {"file", "assembly", "view", "plan", "tools"} <= set(
        studio_ui.RIBBON_KEYS
    )
    tags: list[str] = []
    for page in pages:
        assert page.label and page.groups
        for group in page.groups:
            assert group.caption and group.items
            for item in group.items:
                assert item.kind in ("button", "check")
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


def test_ribbon_command_tokens_are_known_and_noop_is_not_a_command():
    commands = studio_ui.ribbon_commands()
    assert "noop" not in commands
    assert "import_part" in commands and "replan" in commands
    assert "preset:iso" in commands and "help" in commands
    assert len(commands) == len(set(commands))


# ---------------------------------------------------------------------------
# Ribbon builder
# ---------------------------------------------------------------------------
def _ribbon_workspace(monkeypatch):
    monkeypatch.delenv("INSPECT_STUDIO_RIBBON_TAB", raising=False)
    ws = _workspace()
    ws.dpg = _RichDpg()
    ws._preset_calls = []
    ws._preset = ws._preset_calls.append
    ws._pending_commands = []
    return ws


def test_ribbon_builds_every_control_with_zero_arg_button_callbacks(monkeypatch):
    ws = _ribbon_workspace(monkeypatch)
    ws._build_toolbar()
    assert ws._active_ribbon_tab == "file"
    for page in studio_ui.RIBBON_PAGES:
        assert f"ribbon_tab_{page.key}" in ws.dpg.kwargs
        for group in page.groups:
            for item in group.items:
                assert item.tag in ws.dpg.kwargs, item.tag
                assert item.tag in ws.dpg.callbacks, item.tag
                callback, _user_data = ws.dpg.callbacks[item.tag]
                if item.kind == "button":
                    parameters = inspect.signature(callback).parameters.values()
                    assert not any(
                        p.kind
                        in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        for p in parameters
                    ), f"{item.tag} callback must be zero-arg"
    # The tab strip marks exactly the open page with the active theme.
    assert ws.dpg.themes["ribbon_tab_file"] == "studio_theme_ribbon_tab_on"
    for key in studio_ui.RIBBON_KEYS[1:]:
        assert (
            ws.dpg.themes[f"ribbon_tab_{key}"]
            == "studio_theme_ribbon_tab_off"
        )
    # The single primary action keeps the accent fill.
    assert ws.dpg.themes["btn_tb_replan"] == "studio_theme_primary"
    # View presets keep their bound preset when invoked without arguments.
    for preset in ("iso", "top", "front"):
        callback, _user_data = ws.dpg.callbacks[f"btn_tb_view_{preset}"]
        callback()
    assert ws._preset_calls == ["iso", "top", "front"]
    # Command buttons only queue a Ribbon token; pump() executes it later.
    callback, _user_data = ws.dpg.callbacks["btn_tb_import"]
    callback()
    assert ws._pending_commands == ["ribbon:import_part"]
    callback, _user_data = ws.dpg.callbacks["btn_tb_play"]
    callback()
    assert ws._pending_commands[-1] == "ribbon:play"


def test_ribbon_checkbox_callbacks_apply_the_matching_display_flag(
    monkeypatch,
):
    ws = _ribbon_workspace(monkeypatch)
    ws._build_toolbar()
    callback, _user_data = ws.dpg.callbacks["chk_marker_ids_toolbar"]
    assert ws.dpg.kwargs["chk_marker_ids_toolbar"]["default_value"] is True
    # Apply only the pure state layer for this unit check.
    applied = []
    ws._apply = lambda action: applied.append(dict(action))
    callback(None, False)
    assert applied == [{"kind": "marker_ids", "value": False}]

    ws._apply = lambda action: applied.append(dict(action))
    callback_ext, _ = ws.dpg.callbacks["chk_ribbon_external_axes"]
    callback_ext(None, False)
    assert applied[-1] == {"kind": "external_show_axes", "value": False}


def test_ribbon_tab_switch_shows_one_page_and_lights_one_tab(monkeypatch):
    ws = _ribbon_workspace(monkeypatch)
    ws._refresh_labels = lambda: None
    ws._build_toolbar()
    callback, _user_data = ws.dpg.callbacks["ribbon_tab_view"]
    callback()
    assert ws._pending_commands == ["ribbon_tab:view"]

    ws._pump_commands()
    assert ws._active_ribbon_tab == "view"
    for key in studio_ui.RIBBON_KEYS:
        assert ws.dpg.config[f"ribbon_page_{key}"]["show"] is (key == "view")
        assert ws.dpg.themes[f"ribbon_tab_{key}"] == (
            "studio_theme_ribbon_tab_on"
            if key == "view"
            else "studio_theme_ribbon_tab_off"
        )

    # An unknown key is ignored instead of hiding every page.
    ws._set_ribbon_tab("does-not-exist", hint=False)
    assert ws._active_ribbon_tab == "view"


def test_deep_link_env_selects_the_startup_ribbon_page(monkeypatch):
    monkeypatch.setenv("INSPECT_STUDIO_RIBBON_TAB", "plan")
    ws = _workspace()
    ws.dpg = _RichDpg()
    ws._preset = lambda *_a: None
    ws._build_toolbar()
    assert ws._active_ribbon_tab == "plan"
    assert ws.dpg.themes["ribbon_tab_plan"] == "studio_theme_ribbon_tab_on"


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
    }
    extra_expected = {
        "reset_view": (["_ensure_3d_scene", "_on_reset_view"], ()),
        "prev_station": (["_apply"], ({"kind": "station", "value": -1},)),
        "next_station": (["_apply"], ({"kind": "station", "value": 1},)),
        "capture_tab": (["_open_tab"], ("取图",)),
        "side_tree": (["_toggle_side"], ("tree",)),
        "side_panel": (["_toggle_side"], ("panel",)),
    }
    methods = set(direct.values()) | {"_ensure_3d_scene", "_on_reset_view",
                                      "_apply", "_open_tab", "_toggle_side"}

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
