"""Tests for the floating teach pendant at the main view's bottom-right corner.

The joint-angle panel used to live inside the right tab column and folded away
whenever the operator switched away from the 运动学 page.  It is now an
always-visible frosted card anchored to the 3D canvas' bottom-right corner,
with its own pointer ownership so dragging a slider or spinning a numeric box
never orbits, pans, zooms or picks the scene behind it.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import studio_gui, studio_layout, studio_ui  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402


# Viewport-space layout of the fake widget tree (parent chain sums):
# studio_main (0,28) -> scene_panel (60,150) -> scene_image (70,205)
# scene_image occupies (130, 383) .. (1188, 1141).
# joint_dock local (660, 391) -> viewport (720, 569), size 380x292.
_POS = {
    "studio_main": (0.0, 28.0),
    "scene_panel": (60.0, 150.0),
    "scene_image": (70.0, 205.0),
    "joint_dock": (660.0, 391.0),
    "joint_dock_stub": (800.0, 620.0),
}
_SIZES = {
    "scene_image": (1058.0, 758.0),
    "joint_dock": (380.0, 292.0),
    "joint_dock_stub": (240.0, 36.0),
}
_PARENTS = {
    "joint_dock": "scene_panel",
    "joint_dock_stub": "scene_panel",
    "scene_panel": "studio_main",
    "scene_image": "scene_panel",
    "studio_main": None,
}


def _attach_geometry(ws, *, dock_visible=True, stub_visible=False):
    """Installs the DPG geometry queries the hit tests read."""

    def get_pos(tag):
        return _POS.get(tag, (0.0, 0.0))

    def get_size(tag):
        return _SIZES.get(tag, (0.0, 0.0))

    def get_parent(tag):
        return _PARENTS.get(tag)

    def is_visible(tag):
        if tag == "joint_dock":
            return dock_visible
        if tag == "joint_dock_stub":
            return stub_visible
        return False

    ws.dpg.get_item_pos = get_pos
    ws.dpg.get_item_rect_size = get_size
    ws.dpg.get_item_parent = get_parent
    ws.dpg.is_item_visible = is_visible
    return ws


# ---------------------------------------------------------------------------
# Placement: bottom-right of the 3D view, clear of the playback capsule
# ---------------------------------------------------------------------------
def test_build_ui_puts_the_pendant_in_the_viewport_not_the_tab_column():
    src = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    scene = src.split('tag="scene_panel"', 1)[1].split('tag="control_panel"', 1)[0]
    assert "self._build_joint_dock(geo)" in scene
    assert "self._build_joint_dock_stub()" in scene
    panel = src.split('tag="control_panel"', 1)[1]
    assert "self._build_joint_dock(geo)" not in panel
    assert "self._build_joint_dock_stub()" not in panel


def test_sync_anchors_the_card_to_the_image_bottom_right_above_the_capsule():
    ws = _workspace()
    ws.dpg.get_item_pos = lambda tag: _POS.get(tag, (0.0, 0.0))
    ws.dpg.get_item_rect_size = lambda tag: _SIZES.get(tag, (0.0, 0.0))
    geo = studio_layout.compute_geometry(1920, 1080)
    ws._geo = geo
    ws._build_joint_dock(geo)
    ws._build_joint_dock_stub()
    ws._sync_joint_dock(geo)
    dock = ws.dpg.config["joint_dock"]
    # Both ``scene_image`` and ``joint_dock`` are children of ``scene_panel``,
    # so their configured origins share the same parent-relative space.
    img_x, img_y = _POS["scene_image"]
    image_w, image_h = _SIZES["scene_image"]
    # Bottom-right edge with a 14 px margin.
    assert dock["pos"] == [
        int(img_x + image_w - dock["width"] - studio_gui._JOINT_DOCK_FLOAT_MARGIN),
        int(img_y + image_h - studio_gui._JOINT_DOCK_BOTTOM_CLEAR - dock["height"]),
    ]
    assert dock["width"] == studio_gui._JOINT_DOCK_FLOAT_W
    assert dock["height"] == studio_ui.joint_dock_height(6, True)
    # The playback capsule band at the bottom centre stays unobstructed.
    assert dock["pos"][1] + dock["height"] <= img_y + image_h - studio_gui._JOINT_DOCK_BOTTOM_CLEAR
    assert dock["show"] is True
    assert ws.dpg.config["joint_dock_stub"]["show"] is False
    assert ws.dpg.kwargs["joint_dock"]["height"] == dock["height"]


def test_toggling_swaps_the_card_for_the_corner_stub_without_touching_tabs():
    ws = _workspace()
    ws.dpg.get_item_pos = lambda tag: _POS.get(tag, (0.0, 0.0))
    ws.dpg.get_item_rect_size = lambda tag: _SIZES.get(tag, (0.0, 0.0))
    geo = studio_layout.compute_geometry(1600, 1000)
    ws._geo = geo
    ws._joint_dock_open = True
    ws._build_joint_dock(geo)
    ws._build_joint_dock_stub()
    tab_h = ws._joint_scroll_height(geo)
    ws._toggle_joint_dock()
    assert ws._joint_dock_open is False
    assert ws.dpg.config["joint_dock"]["show"] is False
    assert ws.dpg.config["joint_dock_stub"]["show"] is True
    assert ws._joint_scroll_height(geo) == tab_h, "collapsing the overlay must not resize tabs"
    ws._toggle_joint_dock()
    assert ws._joint_dock_open is True
    assert ws.dpg.config["joint_dock"]["show"] is True
    assert ws.dpg.config["joint_dock_stub"]["show"] is False


# ---------------------------------------------------------------------------
# Always visible: page switches never fold it, and the tab column owns the rest
# ---------------------------------------------------------------------------
def test_switching_pages_never_collapses_the_pendant():
    ws = _workspace()
    ws._joint_dock_open = True
    for tag in ("tab_planning", "tab_simulation", "tab_view", "tab_capture", "tab_urdf", "tab_diagnostic"):
        ws._follow_pendant(tag)
        assert ws._joint_dock_open is True, tag
    ws._follow_pendant("tab_kinematics")
    assert ws._joint_dock_open is True


def test_tab_scroll_reclaims_the_whole_panel_between_selector_and_action():
    ws = _workspace()
    geo = studio_layout.compute_geometry(1600, 1000)
    height = ws._joint_scroll_height(geo)
    assert height == geo.body_h - ws._joint_dock_chrome()
    old_with_pendant, old_tabs = studio_ui.panel_split(
        geo.body_h, ws._joint_dof(), joint_open=True, chrome_h=ws._joint_dock_chrome()
    )
    assert old_with_pendant > 0
    assert height == old_tabs + old_with_pendant


# ---------------------------------------------------------------------------
# Pointer ownership: camera / pick never react through the floating card
# ---------------------------------------------------------------------------
def test_joint_dock_hit_test_uses_the_parent_chain_in_viewport_space():
    ws = _attach_geometry(_workspace())
    assert ws._joint_dock_at(720.0, 569.0) is True
    assert ws._joint_dock_at(1099.0, 860.0) is True
    assert ws._joint_dock_at(719.0, 569.0) is False
    assert ws._joint_dock_at(720.0, 862.0) is False
    # The collapsed stub at the same corner owns the pointer too.
    _attach_geometry(ws, dock_visible=False, stub_visible=True)
    assert ws._joint_dock_at(920.0, 770.0) is False  # local (800,620)+scene_panel+main -> y 798
    assert ws._joint_dock_at(920.0, 798.0) is True


def test_scene_hit_test_excludes_the_floating_pendant_only():
    ws = _attach_geometry(_workspace())
    # Inside the picture and outside the card -> a real scene gesture target.
    assert ws._in_scene(300.0, 500.0) is True
    # Inside the picture but over the card -> belongs to the pendant.
    assert ws._in_scene(760.0, 600.0) is False


def test_wheel_over_the_pendant_never_zooms_the_camera():
    ws = _attach_geometry(_workspace())
    ws._distance = 2600.0
    ws._wheel_request = 2.0
    ws._pointer = lambda: (760.0, 600.0)
    ws._preview_popout_at = lambda x, y: None
    ws._preview_at = lambda x, y: None
    ws._canvas_overlay_at = lambda x, y: False
    ws._canvas_is_frozen = lambda: False
    ws._mark_interacting = lambda: pytest.fail("a wheel on the card must not arm the camera")
    ws._pump_wheel()
    assert ws._distance == 2600.0
    assert ws._wheel_request == 0.0
    # Same point outside the card (still on the picture) zooms as before.
    ws._pointer = lambda: (300.0, 500.0)
    ws._wheel_request = 2.0
    ws._mark_interacting = lambda: None
    ws._pump_wheel()
    assert ws._distance == 2440.0


def test_drag_starting_on_the_pendant_never_orbits_picks_or_grabs_a_gizmo():
    ws = _attach_geometry(_workspace())
    ws._pointer = lambda: (760.0, 600.0)
    ws._drag_anchor_pending = True
    ws._mouse_left_down = True
    ws._yaw, ws._pitch = -0.85, 0.42
    ws._camera_drag_active = False
    ws._drag_pos = None
    ws._preview_popout_at = lambda x, y: None
    ws._preview_at = lambda x, y: None
    ws._gizmo_drag_begin = lambda pixel: pytest.fail("pendant click must not grab a gizmo")
    ws._pan_camera = lambda *a: pytest.fail("pendant drag must not pan the camera")
    ws._ensure_3d_scene = lambda: pytest.fail("pendant drag must not touch the 3D scene")
    ws._pump_drag()
    assert (ws._yaw, ws._pitch) == (-0.85, 0.42)
    assert ws._camera_drag_active is False


def test_releasing_a_click_on_the_pendant_never_picks_a_scene_object():
    ws = _attach_geometry(_workspace())
    ws._pick_pending = True
    ws._press_pos = (760.0, 600.0)
    ws._pointer = lambda: (760.0, 600.0)
    ws._apply = lambda *a, **k: pytest.fail("pendant click must not select geometry")
    ws._pump_pick()
    assert ws._press_pos is None
