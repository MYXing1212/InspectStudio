"""T15 GUI fix #4 (P0): DPG callback argument contract.

DearPyGui's ``run_callbacks`` inspects each callback's signature and passes
exactly that many positional args from ``(sender, app_data, user_data, ...)``.
A loop lambda written ``lambda _s, value, idx=index`` has *three* parameters,
so DPG overwrites ``idx`` with ``user_data`` -- ``None`` when the widget sets
none -- and ``int(None)`` raises inside the callback. DPG swallows the
exception, so the joint action is silently dropped and the arm never moves.

Every loop-capturing callback now passes its value through explicit
``user_data``. These tests replay DPG's exact invocation to pin the contract
so a revert to the default-argument form turns them red.
"""

from __future__ import annotations

import inspect
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state  # noqa: E402


class _RecordingDpg:
    """Captures every widget callback exactly as DPG stores it."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.callbacks: dict = {}  # tag -> (callback, user_data)
        self.positions: dict = {}

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, *_a, **_k):
        pass

    def set_item_pos(self, tag, pos):
        self.positions[tag] = pos

    def does_item_exist(self, _tag):
        return False

    def delete_item(self, _tag):
        pass

    @contextmanager
    def child_window(self, **_k):
        yield

    @contextmanager
    def window(self, **_k):
        yield

    @contextmanager
    def tab(self, **_k):
        yield

    @contextmanager
    def tree_node(self, **_k):
        yield

    @contextmanager
    def group(self, **_k):
        yield

    @contextmanager
    def file_dialog(self, **_k):
        yield

    def add_text(self, *_a, **_k):
        pass

    def add_separator(self, *_a, **_k):
        pass

    def add_image(self, *_a, **_k):
        pass

    def add_file_extension(self, *_a, **_k):
        pass

    def _record(self, kwargs):
        tag = kwargs.get("tag")
        if tag:
            self.callbacks[tag] = (kwargs.get("callback"), kwargs.get("user_data"))

    def add_checkbox(self, *_a, **kwargs):
        self._record(kwargs)

    def add_selectable(self, *_a, **kwargs):
        self._record(kwargs)

    def add_combo(self, *_a, **kwargs):
        self._record(kwargs)

    def add_button(self, *_a, **kwargs):
        self._record(kwargs)

    def add_slider_float(self, *_a, **kwargs):
        self._record(kwargs)


def dpg_invoke(entry, app_data):
    """Calls a stored callback the way dearpygui.run_callbacks does."""
    callback, user_data = entry
    count = len(inspect.signature(callback).parameters)
    args = ("sender", app_data, user_data, None)[:count]
    return callback(*args)


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _RecordingDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._replans = 0
    ws._scene_dirty = False
    ws._previews_dirty = False
    ws._robot_kin = None
    ws._joint_slider_rows_built = 0
    ws.frames = {}
    ws.detections = {}
    ws._robot_kin = None
    ws.view_windows = {}
    return ws


def _build_all_callbacks(ws: studio_gui._StudioWorkspace) -> None:
    ws._build_tree_panel()
    ws._build_view_tab()
    ws._add_joint_slider_rows()
    ws.state.views = {name: False for name in studio_state.VIEW_NAMES}
    ws._build_preview_windows()
    ws._preview_transform = {
        name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        for name in studio_state.VIEW_NAMES
    }


def test_every_loop_callback_carries_explicit_non_none_user_data():
    ws = _workspace()
    _build_all_callbacks(ws)
    expected = [
        "tree_chk_arm_base", "tree_chk_sensor_scanner",
        "tree_sel_arm_tool", "tree_sel_scene_workpiece",
        "layer_chk_markers", "layer_chk_workpiece",
        "chk_tracker_left", "chk_scanner_camera",
        "kin_joint_0", "kin_joint_2",
        "mode_tracker_left", "mode_scanner_pointcloud",
    ]
    for tag in expected:
        assert tag in ws.dpg.callbacks, f"{tag} callback not captured"
        callback, user_data = ws.dpg.callbacks[tag]
        assert user_data is not None, f"{tag} must pass user_data explicitly"
        # The 3-parameter signature is what triggers DPG's third-arg injection.
        assert len(inspect.signature(callback).parameters) >= 2


def test_tree_and_layer_and_view_checkboxes_receive_the_right_target():
    ws = _workspace()
    _build_all_callbacks(ws)

    dpg_invoke(ws.dpg.callbacks["tree_chk_arm_base"], False)
    assert ws.state.layers["arm"] is False

    dpg_invoke(ws.dpg.callbacks["tree_chk_sensor_scanner"], False)
    assert ws.state.layers["scanner"] is False

    dpg_invoke(ws.dpg.callbacks["layer_chk_markers"], False)
    assert ws.state.layers["markers"] is False

    dpg_invoke(ws.dpg.callbacks["chk_tracker_left"], True)
    assert ws.state.views["tracker_left"] is True
    assert ws.state.views["tracker_right"] is False


def test_tree_select_and_mode_combo_resolve_the_right_node_and_view():
    ws = _workspace()
    _build_all_callbacks(ws)

    dpg_invoke(ws.dpg.callbacks["tree_sel_scene_workpiece"], None)
    assert ws.state.selected == "scene_workpiece"
    assert "工件" in ws.dpg.values["tree_selected_text"]

    # app_data None (as DPG supplies for a programmatic change) must not
    # prevent the view being resolved from user_data.
    dpg_invoke(ws.dpg.callbacks["mode_tracker_left"], "depth")
    dpg_invoke(ws.dpg.callbacks["mode_scanner_pointcloud"], "gray")
    assert ws.state.view_modes["tracker_left"] == "depth"
    assert ws.state.view_modes["scanner_pointcloud"] == "gray"
    assert ws.state.view_modes["tracker_right"] == "rgb"


def test_joint_slider_callback_moves_the_axis_identified_by_user_data():
    """This is the P0 regression: a swallowed joint action left the arm still.

    The callback now only records the newest value: a drag fires it on every
    mouse-move frame, and the old inline apply (~240 widget writes plus a full
    label refresh) starved the render loop until the preview froze mid-drag.
    ``_pump_joint_input`` is the pump stage that lands it, so the test drains
    one frame the same way the render loop does.
    """
    ws = _workspace()
    _build_all_callbacks(ws)
    assert len(ws.state.joint_angles) == 6

    dpg_invoke(ws.dpg.callbacks["kin_joint_2"], 37.5)
    # Deferred, not swallowed.
    assert ws.state.joint_angles[2] == 0.0
    ws._pump_joint_input()
    assert ws.state.joint_angles[2] == pytest.approx(np.radians(37.5), abs=1e-9)
    assert ws.state.joint_angles[0] == 0.0

    dpg_invoke(ws.dpg.callbacks["kin_joint_0"], -12.0)
    ws._pump_joint_input()
    assert ws.state.joint_angles[0] == pytest.approx(np.radians(-12.0), abs=1e-9)
    assert ws.state.joint_angles[2] == pytest.approx(np.radians(37.5), abs=1e-9)

    # Two events inside one frame: only the newest value is applied, so a fast
    # drag cannot queue up work the canvas has to wait behind.
    dpg_invoke(ws.dpg.callbacks["kin_joint_2"], 10.0)
    dpg_invoke(ws.dpg.callbacks["kin_joint_2"], 55.0)
    ws._pump_joint_input()
    assert ws.state.joint_angles[2] == pytest.approx(np.radians(55.0), abs=1e-9)
