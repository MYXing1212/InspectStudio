# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T53 -- the always-visible pendant, the panel budget, and the empty-layer guard.

These three things were restored after the 2026-12-13 merge (``243c8bf``) put
the right panel back behind a tab bar:

* the six joint sliders must live in a band that is on screen whichever tab is
  open -- the operator touches joints more than anything else while positioning
  the arm, and "switch to the 运动学 tab first" was reported as a defect twice;
* the band and the tab area must be two halves of *one* budget
  (:func:`studio_ui.panel_split`), otherwise a short client lays out more
  children than it has pixels and the pinned action bar slides off the panel;
* a layer with no payload must be skipped, not handed to Filament: an empty
  AABB is a fatal precondition, and ``--studio`` without ``--urdf`` died a
  second after the window appeared because of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import studio_gui, studio_ui  # noqa: E402
from test_t17_studio_layout import _invoke, _workspace  # noqa: E402


# ---------------------------------------------------------------------------
# Panel budget: the pendant and the tab area share one subtraction
# ---------------------------------------------------------------------------
CHROME = 2 * 10 + 8 + studio_ui.ACTION_BAR_H


@pytest.mark.parametrize("body_h", [320, 420, 488, 560, 700, 900, 1200, 1900])
def test_pendant_and_tab_area_never_exceed_the_panel(body_h: int) -> None:
    pendant, tabs = studio_ui.panel_split(body_h, 6, chrome_h=CHROME)
    assert pendant + tabs + CHROME <= body_h
    assert tabs >= studio_ui.MIN_TASK_SCROLL_H or pendant == 0


def test_collapsing_the_pendant_gives_every_pixel_back() -> None:
    open_dock, open_tabs = studio_ui.panel_split(700, 6, chrome_h=CHROME)
    shut_dock, shut_tabs = studio_ui.panel_split(
        700, 6, joint_open=False, chrome_h=CHROME
    )
    assert open_dock > 0
    assert shut_dock == 0
    assert shut_tabs == open_tabs + open_dock


def test_a_short_panel_shrinks_the_pendant_before_the_tabs() -> None:
    """The pinned action bar must never be pushed out of the panel."""
    pendant, tabs = studio_ui.panel_split(320, 6, chrome_h=CHROME)
    assert tabs == studio_ui.MIN_TASK_SCROLL_H
    assert pendant < studio_ui.joint_dock_height(6)


@pytest.mark.parametrize("dof", [1, 4, 6, 7, 9])
def test_the_pendant_never_claims_more_than_its_share(dof: int) -> None:
    pendant, _ = studio_ui.panel_split(700, dof, chrome_h=CHROME)
    assert pendant <= int(0.40 * (700 - CHROME)) + studio_ui.JOINT_DOCK_ROW_H


# ---------------------------------------------------------------------------
# The sliders live in the band, not in a tab
# ---------------------------------------------------------------------------
def test_the_kinematics_tab_no_longer_builds_the_sliders() -> None:
    ws = _workspace()
    ws._build_kinematics_tab()
    assert "kin_joint_0" not in ws.dpg.kwargs, (
        "a slider inside the tab is one tab-switch away from the operator"
    )


def test_the_band_builds_one_slider_per_axis() -> None:
    """The band is the only place the sliders come from (see the test above)."""
    ws = _workspace()
    ws._build_joint_dock(ws._geometry())
    for index in range(len(ws.state.joint_angles)):
        assert f"kin_joint_{index}" in ws.dpg.kwargs
        assert ws.dpg.kwargs[f"kin_joint_{index}"]["format"] == ""


def test_the_band_header_offers_home_random_and_collapse() -> None:
    ws = _workspace()
    ws._build_joint_dock(ws._geometry())
    for tag in ("btn_joint_home", "btn_joint_random", "btn_joint_dock_toggle"):
        callback, _ = ws.dpg.callbacks[tag]
        assert callable(callback), f"{tag} is a dead button"


def test_toggling_the_band_flips_the_flag_and_relabels_the_button() -> None:
    ws = _workspace()
    ws._joint_dock_open = True
    ws._build_joint_dock(ws._geometry())
    ws._toggle_joint_dock()
    assert ws._joint_dock_open is False
    assert ws.dpg.config["btn_joint_dock_toggle"]["label"] == "展开"
    assert ws.dpg.config["joint_dock"]["show"] is False
    ws._toggle_joint_dock()
    assert ws._joint_dock_open is True
    assert ws.dpg.config["joint_dock"]["show"] is True


def test_every_tagged_tab_builds_a_widget_tree() -> None:
    """No dead ends: the tabs an operator drives must produce real widgets.

    The URDF and 诊断 tabs are excluded on purpose: both are plain readouts
    plus a dialog launcher, so a bare workspace records nothing for them --
    the dialog is covered by test_t41 and the console by test_t46.
    """
    ws = _workspace()
    for builder in (
        ws._build_planning_tab,
        ws._build_view_tab,
        ws._build_kinematics_tab,
    ):
        before = len(ws.dpg.kwargs)
        builder()
        assert len(ws.dpg.kwargs) > before, f"{builder.__name__} built nothing"


# ---------------------------------------------------------------------------
# Empty layers are skipped instead of aborting Filament
# ---------------------------------------------------------------------------
def test_a_single_repeated_point_is_an_empty_layer() -> None:
    geometry = _CountingGeometry(points=[[0.0, 0.0, 0.0]])
    assert studio_gui._StudioWorkspace._geometry_is_empty(geometry) is True


def test_a_layer_with_no_payload_is_empty() -> None:
    geometry = _CountingGeometry(points=[])
    assert studio_gui._StudioWorkspace._geometry_is_empty(geometry) is True


def test_a_planar_layer_still_draws() -> None:
    """A ground grid is flat in z; one zero extent is not an empty AABB."""
    geometry = _CountingGeometry(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        low=[0.0, 0.0, 0.0],
        high=[1.0, 1.0, 0.0],
    )
    assert studio_gui._StudioWorkspace._geometry_is_empty(geometry) is False


class _CountingGeometry:
    """Minimal stand-in exposing the buffers and the AABB the guard reads."""

    def __init__(self, **buffers):
        self.low = buffers.pop("low", [0.0, 0.0, 0.0])
        self.high = buffers.pop("high", [0.0, 0.0, 0.0])
        for name, values in buffers.items():
            setattr(self, name, _Buffer(values))

    def get_axis_aligned_bounding_box(self):
        return _Box(self.low, self.high)


class _Buffer:
    def __init__(self, values):
        self._values = list(values)

    def __len__(self):
        return len(self._values)


class _Box:
    def __init__(self, low, high):
        self._low = np.asarray(low, dtype=float)
        self._high = np.asarray(high, dtype=float)

    def get_min_bound(self):
        return self._low

    def get_max_bound(self):
        return self._high


def test_the_home_button_still_homes_every_axis() -> None:
    ws = _workspace()
    ws._build_joint_dock(ws._geometry())
    callback, _ = ws.dpg.callbacks["btn_joint_home"]
    _invoke(callback, None)
    assert all(value == pytest.approx(0.0) for value in ws.state.joint_angles)
