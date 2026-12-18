"""T17: adaptive workspace layout, group toggles and honest control states.

The workspace used to hard-code a 3200x1200 viewport with 830/330/540 child
windows and absolute preview origins. On a 2560x1440 desktop at 150% scaling
that pushed the control panel past the window edge and left the status bar
clipped, and the sensor previews opened at coordinates that only made sense for
the original monitor.

These tests pin the replacements:

* :mod:`sim.studio_layout` computes every size from the client area, so the
  three columns always fit and the preview wall is always on screen;
* the scene-tree group rows toggle whole layer groups through the same state
  transition the rest of the UI uses;
* controls that cannot act are disabled instead of looking live.
"""

from __future__ import annotations

import inspect
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import interactive, studio_gui, studio_layout, studio_state  # noqa: E402


# ---------------------------------------------------------------------------
# Geometry: the three columns always fit the client area
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "client",
    [
        (3840, 2000),   # large desktop
        (2200, 1350),   # 2560x1440 @150% with the preview wall docked
        (1600, 1000),
        (1280, 800),    # small laptop
        (1024, 720),    # below every minimum; must still not overflow
        (1024, 576),    # the audit screenshot: narrow *and* short
    ],
)
def test_columns_never_overflow_the_client_area(client):
    geo = studio_layout.compute_geometry(*client)
    inner = geo.window_w - 2 * studio_layout.WINDOW_PAD
    columns = 1 + int(geo.tree_visible) + int(geo.panel_visible)
    gaps = studio_layout.GAP * (columns - 1)
    used = geo.scene_w + geo.tree_w + geo.panel_w + gaps
    assert used <= inner, "the control panel used to be pushed past the edge"
    # The audit's P0: the returned window must fit the client it was handed.
    # The old code grew a 1024-wide client to 1264 and painted the rest
    # off-screen, so the operator lost the panel and the status bar.
    assert geo.window_w <= client[0]
    assert geo.window_h <= client[1]
    assert geo.scene_w >= 320
    if geo.tree_visible:
        assert geo.tree_w >= studio_layout.MIN_SIDE_W
    else:
        assert geo.tree_w == 0
    if geo.panel_visible:
        assert geo.panel_w >= studio_layout.MIN_PANEL_W
    else:
        assert geo.panel_w == 0
    assert geo.body_h > 0


@pytest.mark.parametrize(
    "client, mode, tree, panel",
    [
        ((1920, 1080), "wide", True, True),
        ((1280, 800), "compact", False, True),
        ((1024, 576), "compact", False, True),
        ((900, 600), "narrow", False, False),
        ((700, 500), "narrow", False, False),
    ],
)
def test_breakpoints_collapse_side_columns_instead_of_growing_the_window(
    client, mode, tree, panel
):
    geo = studio_layout.compute_geometry(*client)
    assert geo.layout_mode == mode
    assert geo.tree_visible is tree
    assert geo.panel_visible is panel
    assert geo.window_w <= client[0]
    assert geo.window_h <= client[1]


def test_narrow_toggle_can_pin_one_side_column():
    """The toolbar toggle pins a column instead of squeezing all three in."""
    assert studio_layout.compute_geometry(1024, 576, side="tree").tree_visible
    assert not studio_layout.compute_geometry(1024, 576, side="tree").panel_visible
    pinned_panel = studio_layout.compute_geometry(1024, 576, side="panel")
    assert pinned_panel.panel_visible and not pinned_panel.tree_visible
    only_scene = studio_layout.compute_geometry(1024, 576, side="scene")
    assert not only_scene.tree_visible and not only_scene.panel_visible
    assert only_scene.scene_w > studio_layout.compute_geometry(1024, 576).scene_w


def test_pinned_side_column_stays_inside_the_client():
    for client in ((1024, 576), (900, 600), (700, 500)):
        for side in ("tree", "panel"):
            geo = studio_layout.compute_geometry(*client, side=side)
            inner = geo.window_w - 2 * studio_layout.WINDOW_PAD
            columns = 1 + int(geo.tree_visible) + int(geo.panel_visible)
            used = geo.scene_w + geo.tree_w + geo.panel_w + studio_layout.GAP * (columns - 1)
            assert used <= inner
            assert geo.window_w <= client[0]


def test_plan_viewport_never_exceeds_a_small_desktop():
    """1024x576 used to plan a 1180x720 viewport that ran off the screen."""
    plan = studio_layout.plan_viewport((1024, 576), 4)
    assert plan.width <= 1024
    assert plan.height <= 576


def test_3d_canvas_fills_the_panel_and_crops_instead_of_stretching():
    for client in ((2400, 1300), (1500, 900), (1200, 760)):
        geo = studio_layout.compute_geometry(*client)
        assert geo.image_w == max(240, geo.scene_w - 20)
        assert geo.image_h == max(160, geo.body_h - studio_layout.SCENE_CHROME_H)
        u0, v0, u1, v1 = geo.uv
        visible_w = (u1 - u0) * studio_layout.SCENE_ASPECT
        visible_h = (v1 - v0) * 1.0
        # The visible texture area keeps the render aspect: no stretching.
        assert visible_w / visible_h == pytest.approx(geo.image_w / geo.image_h, rel=0.03)


def test_measured_scene_chrome_fills_the_canvas_panel():
    """A stale 152 px reserve left a dead band under the 3D render.

    The live workspace measures the hint row + paddings and passes it in; the
    image must then fill the rest of the panel instead of stopping ~90 px short.
    """
    geo = studio_layout.compute_geometry(1600, 1000, scene_chrome_h=64)
    assert geo.scene_chrome_h == 64
    assert geo.image_h == geo.body_h - 64
    # The uv still covers the widget: filling the panel never stretches.
    u0, v0, u1, v1 = geo.uv
    assert (u1 - u0) > 0 and (v1 - v0) > 0

    # A user-dragged column width must not silently drop back to the constant.
    out = studio_layout.apply_split_overrides(geo, {"tree": 360})
    assert out.scene_chrome_h == 64
    assert out.image_h == out.body_h - 64


def test_default_scene_chrome_matches_the_measured_truth():
    geo = studio_layout.compute_geometry(1600, 1000)
    assert geo.scene_chrome_h == studio_layout.SCENE_CHROME_H
    # The old 152 reserved two button rows that are no longer in flow.
    assert studio_layout.SCENE_CHROME_H < 120


def test_measure_scene_chrome_reads_the_image_offset_and_bottom_pad():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = types.SimpleNamespace(
        get_item_pos=lambda tag: (0, 56),
        get_item_rect_size=lambda tag: (632, 342),
        does_item_exist=lambda tag: True,
    )
    assert ws._measure_scene_chrome() == 56 + studio_layout.WINDOW_PAD_Y

    # Before the first layout the image reports 0: fall back to the constant.
    ws.dpg = types.SimpleNamespace(
        get_item_pos=lambda tag: (0, 0),
        get_item_rect_size=lambda tag: (0, 0),
        does_item_exist=lambda tag: True,
    )
    assert ws._measure_scene_chrome() is None


def test_fit_uv_crops_the_surplus_axis_only():
    assert studio_layout.fit_uv(1600, 1000) == (0.0, 0.0, 1.0, 1.0)
    wide = studio_layout.fit_uv(3200, 1000)
    assert wide[0] == 0.0 and wide[2] == 1.0 and 0.0 < wide[1] < 0.5
    tall = studio_layout.fit_uv(1000, 3200)
    assert tall[1] == 0.0 and tall[3] == 1.0 and 0.0 < tall[0] < 0.5


def test_larger_client_gives_a_larger_scene_but_capped_side_columns():
    small = studio_layout.compute_geometry(1400, 900)
    large = studio_layout.compute_geometry(2600, 1500)
    assert large.scene_w > small.scene_w
    assert large.tree_w <= studio_layout.MAX_TREE_W
    assert large.panel_w <= studio_layout.MAX_PANEL_W


def test_scene_rect_excludes_the_button_rows():
    geo = studio_layout.compute_geometry(2200, 1300)
    left, top, width, height = geo.scene_rect()
    # The rail (and, on a wide layout, the tree) sits left of the canvas, so the
    # rect starts past both columns instead of at the window padding.
    expected_left = float(studio_layout.WINDOW_PAD + geo.rail_w + studio_layout.GAP)
    if geo.tree_visible:
        expected_left += float(geo.tree_w + studio_layout.GAP)
    assert (left, top) == (expected_left, float(studio_layout.WINDOW_PAD))
    assert height < geo.body_h, "the bottom button rows must not orbit the camera"
    assert width == geo.scene_w


# ---------------------------------------------------------------------------
# Viewport + preview wall placement
# ---------------------------------------------------------------------------
def test_wide_display_puts_the_previews_in_a_strip_under_the_workspace():
    plan = studio_layout.plan_viewport((2560, 1440), 4)
    assert plan.arrangement.mode == "bottom"
    assert plan.app_width == plan.width
    assert plan.app_height < plan.height
    # One row, reading order, fully inside the viewport.
    positions = plan.previews
    assert positions["tracker_left"][1] == positions["scanner_pointcloud"][1]
    for x, y in positions.values():
        assert 0 <= x <= plan.width - studio_layout.PREVIEW_WINDOW[0]
        assert y + studio_layout.PREVIEW_WINDOW[1] <= plan.height


def test_right_wall_is_used_when_a_strip_does_not_fit():
    # 1504 wide cannot hold a 2040 px strip, but can hold a 1024 px wall.
    arrangement = studio_layout.arrange_workspace(1504, 1100, list(studio_layout.PREVIEW_ORDER))
    assert arrangement.mode in ("right", "float")
    for x, y in arrangement.previews.values():
        assert 0 <= x <= 1504 - studio_layout.PREVIEW_WINDOW[0]
        assert 0 <= y <= 1100 - studio_layout.PREVIEW_WINDOW[1]


def test_narrow_display_floats_previews_and_keeps_them_on_screen():
    arrangement = studio_layout.arrange_workspace(1300, 800, list(studio_layout.PREVIEW_ORDER))
    assert arrangement.mode == "float"
    assert arrangement.app_w == 1300 and arrangement.app_h == 800
    for x, y in arrangement.previews.values():
        assert 0 <= x <= 1300 - studio_layout.PREVIEW_WINDOW[0]
        assert 0 <= y <= 800 - studio_layout.PREVIEW_WINDOW[1]


def test_arrangement_keeps_wall_order_when_a_preview_is_added():
    two = studio_layout.arrange_workspace(2400, 1200, ["scanner_camera", "tracker_left"])
    assert list(two.previews) == ["tracker_left", "scanner_camera"]


@pytest.mark.parametrize("names", [(), list(studio_layout.PREVIEW_ORDER)])
def test_reserved_top_band_pushes_the_workspace_below_the_menu_bar(names):
    """A workspace at y=0 has its first row painted over by the menu bar."""
    band = studio_layout.MENU_BAR_HEIGHT
    plain = studio_layout.arrange_workspace(2400, 1200, names)
    shifted = studio_layout.arrange_workspace(2400, 1200, names, reserve_top=band)
    assert plain.app_top == 0
    assert shifted.app_top == band
    # The workspace gives up exactly the band so it still ends inside the client.
    assert shifted.app_h == plain.app_h - band
    assert band + shifted.app_h <= 1200
    if names:
        # Bottom strip stays anchored to the bottom edge, i.e. below the
        # shrunken workspace rather than under the menu bar.
        assert shifted.mode == "bottom"
        assert min(top for _left, top in shifted.previews.values()) >= (
            band + shifted.app_h
        )
        for left, top in shifted.previews.values():
            assert top + studio_layout.PREVIEW_WINDOW[1] <= 1200


def test_reserved_top_band_keeps_a_floating_wall_on_screen():
    band = studio_layout.MENU_BAR_HEIGHT
    names = list(studio_layout.PREVIEW_ORDER)
    plain = studio_layout.arrange_workspace(1504, 1100, names)
    shifted = studio_layout.arrange_workspace(1504, 1100, names, reserve_top=band)
    assert plain.mode in ("right", "float")
    assert shifted.mode == plain.mode
    for name, (left, top) in shifted.previews.items():
        assert left == plain.previews[name][0]
        # Centred vertically, so the wall moves down by less than the full band
        # -- but it must never start under the menu bar or leave the screen.
        assert top >= band
        assert top + studio_layout.PREVIEW_WINDOW[1] <= 1100


def test_reserved_top_band_is_clamped_to_leave_a_usable_client_area():
    huge = studio_layout.arrange_workspace(1600, 900, [], reserve_top=5000)
    assert huge.app_h >= 400
    assert huge.app_top <= 500


def test_no_previews_means_no_wall_and_a_near_full_width_window():
    plan = studio_layout.plan_viewport((2560, 1440), 0)
    assert plan.docked is False
    assert plan.previews == {}
    assert plan.width == int(2560 * 0.94)


def test_preview_grid_reading_order_and_wall_size():
    names = list(studio_layout.PREVIEW_ORDER)
    grid = studio_layout.preview_grid(names, (100, 50))
    width, height = studio_layout.PREVIEW_WINDOW
    step_x = width + studio_layout.GAP
    step_y = height + studio_layout.GAP
    assert grid["tracker_left"] == (100.0, 50.0)
    assert grid["tracker_right"] == (100.0 + step_x, 50.0)
    assert grid["scanner_camera"] == (100.0, 50.0 + step_y)
    assert grid["scanner_pointcloud"] == (100.0 + step_x, 50.0 + step_y)
    assert studio_layout.wall_size(4) == (2 * width + 3 * studio_layout.GAP,
                                         2 * height + 3 * studio_layout.GAP)


def test_fit_preview_on_screen_never_returns_a_negative_origin():
    assert studio_layout.fit_preview_on_screen((-500, -80), (500, 404), (1920, 1080)) == (0.0, 0.0)
    assert studio_layout.fit_preview_on_screen((9999, 9999), (500, 404), (1920, 1080)) == (
        1920.0 - 500.0,
        1080.0 - 404.0,
    )


def test_desktop_size_falls_back_instead_of_raising(monkeypatch):
    import ctypes

    class _Boom:
        @property
        def windll(self):
            raise OSError("no win32")

    monkeypatch.setattr(ctypes, "windll", _Boom(), raising=False)
    assert studio_layout.desktop_size() == (1920, 1080)


# ---------------------------------------------------------------------------
# Scene-tree groups are one data source
# ---------------------------------------------------------------------------
def test_tree_groups_cover_every_layer_node_exactly_once():
    members = [node for nodes in studio_state.TREE_GROUPS.values() for node in nodes]
    layer_nodes = [node for node, _label, layer in studio_state.SCENE_TREE if layer]
    assert sorted(members) == sorted(layer_nodes)
    assert len(members) == len(set(members))


def test_tree_group_action_toggles_all_member_layers():
    state = studio_state.StudioState()
    result = studio_state.apply_action(state, {"kind": "tree_group", "name": "root_arm"})
    assert result == "tree_group:root_arm:off"
    assert state.layers["arm"] is False
    # The tool row is the mounted Scanner, so the group eye also covers it.
    assert state.layers["scanner"] is False
    assert state.arm_parts == {"arm_base": False, "arm_links": False}

    # Second click flips the whole group back on.
    studio_state.apply_action(state, {"kind": "tree_group", "name": "root_arm"})
    assert state.layers["arm"] is True
    assert state.layers["scanner"] is True
    assert state.arm_parts == {"arm_base": True, "arm_links": True}


def test_partial_arm_group_comes_back_fully_on_with_one_click():
    state = studio_state.StudioState()
    studio_state.apply_action(
        state, {"kind": "tree_visibility", "name": "arm_base", "value": False}
    )
    assert studio_state.tree_group_visible(state, "root_arm") is False
    # A partially hidden group flips to fully shown, not fully hidden.
    studio_state.apply_action(state, {"kind": "tree_group", "name": "root_arm"})
    assert state.arm_parts == {"arm_base": True, "arm_links": True}
    assert state.layers["arm"] is True
    assert state.layers["scanner"] is True
    assert studio_state.tree_group_visible(state, "root_arm") is True


def test_tree_group_partial_state_flips_to_on_not_off():
    state = studio_state.StudioState()
    state.layers["heatmap"] = False
    # "检测场景" holds workpiece/markers/heatmap/obstacles; one off -> click = all on.
    studio_state.apply_action(state, {"kind": "tree_group", "name": "root_scene"})
    assert all(state.layers[name] for name in ("workpiece", "markers", "heatmap", "obstacles"))


def test_tree_group_rejects_unknown_or_leaf_nodes():
    state = studio_state.StudioState()
    assert studio_state.apply_action(
        state, {"kind": "tree_group", "name": "arm_base"}
    ) == "ignored:tree_group"


def test_tree_group_layers_are_distinct_and_ordered():
    # arm rows share the arm layer for base/links; the tool row is the mounted
    # Scanner on tool0, so it contributes the scanner layer to the group.
    assert studio_state.tree_group_layers("root_arm") == ("arm", "scanner")
    assert studio_state.tree_group_layers("root_sensors") == (
        "tracker",
        "scanner",
        "stations",
    )


# ---------------------------------------------------------------------------
# Layer mapping is shared with the Open3D front end
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "layer, expected",
    [
        ("workpiece", "workpiece"),
        ("obstacle_0", "obstacles"),
        ("arm_skeleton", "arm"),
        ("tracker_cameras", "tracker"),
        ("markers_visible", "markers"),
        ("markers_invisible", "markers"),
        ("coverage_heatmap", "heatmap"),
        ("path", "path"),
        ("path_collision", "path"),
        ("stations_axis_2", "stations"),
        ("scanner_body", "scanner"),
        ("tracker_body_0", "tracker"),
        ("urdf:base_link", "arm"),
    ],
)
def test_layer_group_matches_the_shared_mapping(layer, expected):
    assert studio_gui._layer_group(layer) == expected
    if not layer.startswith("urdf:"):
        assert studio_gui._layer_group(layer) == interactive.layer_group(layer) or (
            interactive.layer_group(layer) == expected
        )


def test_every_mapped_group_is_a_real_visibility_switch():
    state = studio_state.StudioState()
    for name in (
        "workpiece", "obstacle_0", "arm_skeleton", "tracker_cameras",
        "markers_visible", "coverage_heatmap", "path", "path_collision",
        "stations_axis_0", "scanner_body",
    ):
        assert studio_gui._layer_group(name) in state.layers


# ---------------------------------------------------------------------------
# Widget-level behaviour with a recording DearPyGui double
# ---------------------------------------------------------------------------
class _RichDpg:
    """Records tags, values, callbacks, enabled flags and positions."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.callbacks: dict = {}
        self.positions: dict = {}
        self.config: dict = {}
        self.kwargs: dict = {}
        self.themes: dict = {}
        self.mouse = (100.0, 100.0)

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(tag, {}).update(kwargs)

    def set_item_pos(self, tag, pos):
        self.positions[tag] = list(pos)

    def bind_item_theme(self, tag, theme):
        self.themes[tag] = theme

    def does_item_exist(self, _tag):
        return True

    def get_mouse_pos(self, local=False):
        return self.mouse

    def get_viewport_client_width(self):
        return 2000

    def get_viewport_client_height(self):
        return 1100

    def show_item(self, _tag):
        pass

    @contextmanager
    def window(self, **_k):
        yield

    @contextmanager
    def child_window(self, **_k):
        tag = _k.get("tag")
        if tag:
            self.kwargs[tag] = dict(_k)
        yield

    @contextmanager
    def tab(self, **_k):
        yield

    @contextmanager
    def group(self, **_k):
        yield

    @contextmanager
    def file_dialog(self, **_k):
        yield

    def add_text(self, *_a, **_k):
        pass

    def add_spacer(self, *_a, **_k):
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
            self.kwargs[tag] = dict(kwargs)
        return tag

    def add_checkbox(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_selectable(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_combo(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_input_text(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_input_float(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_input_int(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_spacer(self, *_a, **_k):
        pass

    def add_button(self, *_a, **kwargs):
        return self._record(kwargs)

    def add_slider_float(self, *_a, **kwargs):
        return self._record(kwargs)


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _RichDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._replans = 0
    ws._scene_dirty = False
    ws._previews_dirty = False
    ws._robot_kin = None
    ws._urdf = None
    ws._playing = False
    ws._joint_slider_rows_built = 0
    ws.frames = {}
    ws.detections = {}
    ws.view_windows = {name: False for name in studio_state.VIEW_NAMES}
    ws._preview_transform = {
        name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        for name in studio_state.VIEW_NAMES
    }
    ws._status_hint = ""
    return ws


def _invoke(callback, user_data, app_data=None):
    params = len(inspect.signature(callback).parameters)
    callback(*("sender", app_data, user_data, None)[:params])


def test_tree_group_checkbox_toggles_the_group_and_repaints():
    ws = _workspace()
    ws._build_tree_panel()
    callback, user_data = ws.dpg.callbacks["tree_group_root_sensors"]
    assert user_data == "root_sensors"

    _invoke(callback, user_data, False)
    assert ws.state.layers["tracker"] is False
    assert ws.state.layers["scanner"] is False
    assert ws.state.layers["stations"] is False
    assert ws.state.layers["workpiece"] is True
    assert ws._scene_dirty is True
    # Every child checkbox mirrors the group state.
    assert ws.dpg.values["tree_chk_sensor_tracker"] is False
    assert ws.dpg.values["tree_chk_arm_base"] is True


def test_arm_part_checkbox_hides_only_its_own_part():
    ws = _workspace()
    ws._build_tree_panel()
    ws._sync_tree_checks()
    assert ws.dpg.values["tree_chk_arm_base"] is True
    assert ws.dpg.values["tree_chk_arm_links"] is True
    assert ws.dpg.values["tree_chk_arm_tool"] is True
    assert ws.dpg.values["tree_group_root_arm"] is True

    callback, user_data = ws.dpg.callbacks["tree_chk_arm_base"]
    _invoke(callback, user_data, False)
    assert ws.state.arm_parts == {"arm_base": False, "arm_links": True}
    assert ws.state.layers["arm"] is True, "the shared arm layer must stay on"
    assert ws.state.layers["scanner"] is True, "the mounted tool stays visible"
    assert ws.dpg.values["tree_chk_arm_base"] is False
    assert ws.dpg.values["tree_chk_arm_links"] is True
    assert ws.dpg.values["tree_chk_arm_tool"] is True
    assert ws.dpg.values["tree_group_root_arm"] is False, "group eye shows partial"
    # A partially hidden group stays readable; only the hidden row recedes.
    assert ws.dpg.themes["tree_sel_arm_base"] == "studio_theme_tree_hidden"
    assert ws.dpg.themes["tree_sel_arm_links"] == "studio_theme_section"
    assert ws.dpg.themes["tree_sel_root_arm"] == "studio_theme_section"

    # The tool row hides only the mounted Scanner; the shared sensor-scanner
    # checkbox mirrors the same layer.
    callback, user_data = ws.dpg.callbacks["tree_chk_arm_tool"]
    _invoke(callback, user_data, False)
    assert ws.state.layers["scanner"] is False
    assert ws.state.layers["arm"] is True
    assert ws.state.arm_parts == {"arm_base": False, "arm_links": True}
    assert ws.dpg.values["tree_chk_sensor_scanner"] is False
    assert ws.dpg.values["tree_chk_arm_tool"] is False


def test_arm_links_checkbox_keeps_the_base_and_tool_visible():
    ws = _workspace()
    ws._build_tree_panel()
    ws._sync_tree_checks()
    callback, user_data = ws.dpg.callbacks["tree_chk_arm_links"]
    _invoke(callback, user_data, False)
    assert ws.state.arm_parts == {"arm_base": True, "arm_links": False}
    assert ws.state.layers["arm"] is True
    assert ws.state.layers["scanner"] is True
    assert ws.dpg.values["tree_chk_arm_base"] is True
    assert ws.dpg.values["tree_chk_arm_links"] is False
    assert ws.dpg.values["tree_chk_arm_tool"] is True


def test_arm_group_eye_hides_and_restores_every_part_and_the_tool():
    ws = _workspace()
    ws._build_tree_panel()
    callback, user_data = ws.dpg.callbacks["tree_group_root_arm"]
    _invoke(callback, user_data, False)
    assert ws.state.layers["arm"] is False
    assert ws.state.layers["scanner"] is False
    assert ws.state.arm_parts == {"arm_base": False, "arm_links": False}
    for tag in ("tree_chk_arm_base", "tree_chk_arm_links", "tree_chk_arm_tool"):
        assert ws.dpg.values[tag] is False
    _invoke(callback, user_data, True)
    assert ws.state.layers["arm"] is True
    assert ws.state.layers["scanner"] is True
    assert ws.state.arm_parts == {"arm_base": True, "arm_links": True}
    assert ws.dpg.values["tree_chk_arm_base"] is True
    assert ws.dpg.values["tree_chk_arm_tool"] is True


def test_show_all_layers_restores_arm_parts_and_tool():
    ws = _workspace()
    ws._build_tree_panel()
    studio_state.apply_action(
        ws.state, {"kind": "tree_group", "name": "root_arm", "value": False}
    )
    ws._on_show_all_layers()
    assert ws.state.arm_parts == {"arm_base": True, "arm_links": True}
    assert ws.state.layers["arm"] is True
    assert ws.state.layers["scanner"] is True


def test_tree_panel_group_rows_are_derived_from_the_catalogue():
    ws = _workspace()
    ws._build_tree_panel()
    for group_id in studio_state.TREE_GROUPS:
        assert f"tree_group_{group_id}" in ws.dpg.callbacks
    for node_id, _label, layer in studio_state.SCENE_TREE:
        if layer:
            assert f"tree_chk_{node_id}" in ws.dpg.callbacks


def test_tree_headline_keeps_information_and_drops_the_gloss():
    head = studio_gui._tree_primary_label
    assert head("基座 / base_link") == "基座"
    assert head("机械臂 (Robot Arm)") == "机械臂"
    assert head("可扫描区域 (Scan Coverage)") == "可扫描区域"
    # "(6 轴)" is a note, not a translation: dropping it would lose meaning.
    assert head("关节连杆 (6 轴)") == "关节连杆 (6 轴)"
    assert head("Tracker 双目") == "Tracker 双目"


def test_group_headers_are_selectable_and_count_their_members():
    ws = _workspace()
    ws._build_tree_panel()
    for group_id, members in studio_state.TREE_GROUPS.items():
        assert f"tree_sel_{group_id}" in ws.dpg.callbacks
        assert f"tree_expand_{group_id}" in ws.dpg.callbacks
        label = ws.dpg.kwargs[f"tree_sel_{group_id}"]["label"]
        assert label.endswith(f" · {len(members)}"), label
    # The header row carries the whole-group box; the member rows keep their
    # own boxes already pinned by the catalogue test above.
    for group_id in studio_state.TREE_GROUPS:
        assert f"tree_group_{group_id}" in ws.dpg.callbacks


def test_chevron_collapses_and_restores_a_group_without_losing_state():
    ws = _workspace()
    ws._build_tree_panel()
    callback, user_data = ws.dpg.callbacks["tree_expand_root_sensors"]
    assert user_data == "root_sensors"
    _invoke(callback, user_data)  # collapse
    assert ws.dpg.config["tree_children_root_sensors"]["show"] is False
    assert (
        ws.dpg.config["tree_expand_root_sensors"]["label"]
        == studio_gui.studio_ui.TREE_CHEVRON_CLOSED
    )
    _invoke(callback, user_data)  # expand again
    assert ws.dpg.config["tree_children_root_sensors"]["show"] is True
    assert (
        ws.dpg.config["tree_expand_root_sensors"]["label"]
        == studio_gui.studio_ui.TREE_CHEVRON_OPEN
    )


def test_tree_rows_use_guided_elbows_and_subsystem_tones():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_tree_panel)
    # Children hang off the group header through box-drawing elbows, and the
    # body is a separate scroll region so the header never scrolls away.
    assert "TREE_BRANCH_LAST" in source and "TREE_BRANCH" in source
    assert "TREE_TONES" in source
    assert 'tag="tree_body"' in source
    assert "tree_group_row_" in source
    # The chevron has its own flat theme, registered beside the other state
    # themes and bound per button.
    src = inspect.getsource(studio_gui._StudioWorkspace._bind_state_themes)
    assert '"studio_theme_tree_chevron"' in src
    assert '"studio_theme_tree_chevron"' in source
    # Industrial hierarchy: tinted group bands, a compact right-hand eye
    # column and a live filter, not body-font boxes in the middle of rows.
    assert "tree_band_" in source and 'tag="tree_filter"' in source
    assert '"studio_theme_tree_eye"' in source and '"studio_theme_tree_eye"' in src
    assert "studio_theme_tree_band_" in src


def test_tree_bands_and_leaf_rows_share_one_name_width_and_eye_column():
    ws = _workspace()
    ws._build_tree_panel()
    inner = 340 - 2 * studio_gui.studio_layout.WINDOW_PAD
    name_w = studio_gui.studio_ui.tree_name_width(inner)
    for group_id in studio_state.TREE_GROUPS:
        band = ws.dpg.kwargs[f"tree_band_{group_id}"]
        assert band["width"] == inner
        assert band["height"] == studio_gui.studio_ui.TREE_BAND_H
        assert ws.dpg.kwargs[f"tree_sel_{group_id}"]["width"] == name_w
        assert (
            ws.dpg.themes[f"tree_band_{group_id}"]
            == f"studio_theme_tree_band_{group_id}"
        )
        assert ws.dpg.themes[f"tree_group_{group_id}"] == "studio_theme_tree_eye"
    for node_id, _label, layer in studio_state.SCENE_TREE:
        if not layer:
            continue
        assert ws.dpg.kwargs[f"tree_sel_{node_id}"]["width"] == name_w
        assert ws.dpg.themes[f"tree_chk_{node_id}"] == "studio_theme_tree_eye"
        assert ws.dpg.kwargs[f"tree_elbow_{node_id}"]["width"] == (
            studio_gui.studio_ui.TREE_ELBOW_W
        )
    assert ws.dpg.themes["tree_body"] == "studio_theme_tree_body"
    # The guide column hangs exactly under the disclosure chevron column.
    ui = studio_gui.studio_ui
    assert ui.TREE_INDENT + ui.TREE_ELBOW_W == ui.TREE_CHEVRON_W


def test_tree_filter_hides_non_matches_and_auto_expands_the_hits():
    ws = _workspace()
    ws._build_tree_panel()
    collapse, group = ws.dpg.callbacks["tree_expand_root_sensors"]
    _invoke(collapse, group)  # operator had this group closed
    callback, user_data = ws.dpg.callbacks["tree_filter"]
    _invoke(callback, user_data, "tracker")
    config = ws.dpg.config
    assert config["tree_branch_root_arm"]["show"] is False
    assert config["tree_row_arm_base"]["show"] is False
    assert config["tree_row_sensor_tracker"]["show"] is True
    assert config["tree_row_sensor_scanner"]["show"] is False
    # A hit re-opens its group even though the operator had collapsed it.
    assert config["tree_children_root_sensors"]["show"] is True
    assert config["tree_expand_root_sensors"]["label"] == (
        studio_gui.studio_ui.TREE_CHEVRON_OPEN
    )
    assert ws.dpg.values["tree_summary"].startswith("匹配 ")


def test_tree_filter_clear_restores_rows_and_the_collapsed_groups():
    ws = _workspace()
    ws._build_tree_panel()
    collapse, group = ws.dpg.callbacks["tree_expand_root_sensors"]
    _invoke(collapse, group)
    callback, user_data = ws.dpg.callbacks["tree_filter"]
    _invoke(callback, user_data, "tracker")
    _invoke(callback, user_data, "")
    config = ws.dpg.config
    assert config["tree_branch_root_arm"]["show"] is True
    assert config["tree_row_arm_base"]["show"] is True
    assert config["tree_children_root_sensors"]["show"] is False
    assert config["tree_expand_root_sensors"]["label"] == (
        studio_gui.studio_ui.TREE_CHEVRON_CLOSED
    )
    assert ws.dpg.values["tree_summary"] == ws._tree_summary()


def test_expand_and_collapse_all_reach_every_group():
    ws = _workspace()
    ws._build_tree_panel()
    callback, user_data = ws.dpg.callbacks["btn_tree_collapse_all"]
    _invoke(callback, user_data)
    for group_id in studio_state.TREE_GROUPS:
        assert ws.dpg.config[f"tree_children_{group_id}"]["show"] is False
        assert ws.dpg.config[f"tree_expand_{group_id}"]["label"] == (
            studio_gui.studio_ui.TREE_CHEVRON_CLOSED
        )
    callback, user_data = ws.dpg.callbacks["btn_tree_expand_all"]
    _invoke(callback, user_data)
    for group_id in studio_state.TREE_GROUPS:
        assert ws.dpg.config[f"tree_children_{group_id}"]["show"] is True
        assert ws.dpg.config[f"tree_expand_{group_id}"]["label"] == (
            studio_gui.studio_ui.TREE_CHEVRON_OPEN
        )


def test_hidden_layers_dim_their_row_and_badge_but_selection_wins():
    ws = _workspace()
    ws._build_tree_panel()
    # Hide the whole arm group (arm layer + both part switches + the mounted
    # Scanner tool) so the group row itself is fully hidden.
    studio_state.apply_action(
        ws.state, {"kind": "tree_group", "name": "root_arm", "value": False}
    )
    ws._sync_tree_checks()
    palette = studio_gui.studio_ui.PALETTE
    assert ws.dpg.themes["tree_sel_arm_base"] == "studio_theme_tree_hidden"
    assert ws.dpg.themes["tree_sel_root_arm"] == "studio_theme_tree_hidden"
    assert ws.dpg.config["tree_icon_arm_base"]["color"] == palette["text_muted"]
    assert ws.dpg.config["tree_gicon_root_arm"]["color"] == palette["text_muted"]
    # A visible sibling keeps its subsystem colour.
    assert ws.dpg.config["tree_icon_sensor_tracker"]["color"] == palette["info"]
    ws.state.selected = "arm_base"
    ws._sync_tree_checks()
    assert ws.dpg.themes["tree_sel_arm_base"] == "studio_theme_tree_selected"


def test_show_all_layers_recovers_after_hiding_everything():
    ws = _workspace()
    ws._build_tree_panel()
    for layer in list(ws.state.layers):
        ws.state.layers[layer] = False
    ws._on_show_all_layers()
    assert all(ws.state.layers.values())
    assert ws._scene_dirty is True


def test_station_buttons_are_disabled_without_measurement_stations():
    ws = _workspace()
    ws.state.station_count = 0
    ws._refresh_labels()
    for tag in ("btn_prev_station", "btn_next_station", "btn_play"):
        assert ws.dpg.themes[tag] == studio_gui._DISABLED_THEME
    assert ws.dpg.config["btn_play"]["label"] == "» 播放"


def test_play_button_mirrors_the_playback_state():
    ws = _workspace()
    ws.state.station_count = 3
    ws.state.station_index = 0
    ws._playing = True
    ws._refresh_labels()
    assert ws.dpg.themes["btn_play"] == 0, "a live button must not look disabled"
    assert ws.dpg.config["btn_play"]["label"] == "‖ 暂停"
    ws._playing = False
    ws._refresh_labels()
    assert ws.dpg.config["btn_play"]["label"] == "» 播放"


def test_view_toggle_syncs_checkbox_and_menu_entry():
    ws = _workspace()
    ws._apply({"kind": "view", "name": "tracker_left", "value": True})
    assert ws.view_windows["tracker_left"] is True
    # Opening a feed makes it the primary panel and keeps its control in sync.
    assert ws._preview_tab == "tracker_left"
    assert ws.dpg.values["chk_tracker_left"] is True
    assert ws.dpg.values["view_toggle_tracker_left"] is True
    assert ws.dpg.values["menu_view_tracker_left"] is True

    ws._apply({"kind": "view", "name": "tracker_left", "value": False})
    ws._arrange_previews()
    assert ws.dpg.config["view_panel_tracker_left"]["show"] is False
    assert ws.dpg.values["chk_tracker_left"] is False
    assert ws.dpg.values["view_toggle_tracker_left"] is False


def test_preview_routing_follows_every_checked_panel():
    ws = _workspace()
    ws._plan = studio_layout.plan_viewport((1920, 1080), 0)
    ws._geo = studio_layout.compute_geometry(1800, 1000)
    ws.view_windows["tracker_left"] = True
    ws.view_windows["scanner_camera"] = True
    ws._arrange_previews()
    # Both checked feeds are on screen side by side; each picture owns its
    # own hit rectangle.
    assert ws._preview_tab == "tracker_left"
    assert set(ws._preview_origins) == {"tracker_left", "scanner_camera"}
    left = ws._preview_origins["tracker_left"]
    second = ws._preview_origins["scanner_camera"]
    image_h = ws._preview_image_h
    assert ws._preview_at(left[0] + 5, left[1] + 5) == "tracker_left"
    assert ws._preview_at(second[0] + 5, second[1] + 5) == "scanner_camera"
    assert ws._preview_at(left[0] + 5, left[1] + image_h + 3) is None
    # A closed preview must never swallow a drag.
    ws.view_windows["tracker_left"] = False
    ws.view_windows["scanner_camera"] = False
    ws._arrange_previews()
    assert ws._preview_at(left[0] + 5, left[1] + 5) is None


def test_layout_now_resizes_the_columns_to_the_live_client_area():
    ws = _workspace()
    ws._geo = studio_layout.compute_geometry(1600, 1000)
    ws._layout_now()
    geo = ws._geo
    band = studio_layout.MENU_BAR_HEIGHT
    # The workspace loses the menu bar band: the bar is painted over the client
    # area, so a window placed at y=0 would have its first row covered.
    assert geo.window_w == 2000 and geo.window_h == 1100 - band
    assert ws.dpg.config["studio_main"]["pos"] == [0, band]
    assert ws.dpg.config["scene_panel"]["width"] == geo.scene_w
    assert ws.dpg.config["tree_panel"]["width"] == geo.tree_w
    assert ws.dpg.config["control_panel"]["width"] == geo.panel_w
    assert ws.dpg.config["scene_image"]["width"] == geo.image_w
    assert ws.dpg.config["scene_image"]["height"] == geo.image_h


def test_narrow_layout_hides_the_tree_and_keeps_the_main_window_on_screen():
    """1024x576 must not plan a 1264-wide window that runs off the screen."""
    ws = _workspace()
    ws.dpg.get_viewport_client_width = lambda: 1024
    ws.dpg.get_viewport_client_height = lambda: 576
    ws._geo = studio_layout.compute_geometry(1600, 1000)
    ws._layout_now()
    geo = ws._geo
    assert geo.window_w <= 1024 and geo.window_h <= 576 - studio_layout.MENU_BAR_HEIGHT
    assert ws.dpg.config["studio_main"]["width"] <= 1024
    # The tree collapses instead of being squeezed; the panel stays.
    assert geo.layout_mode == "compact"
    assert ws.dpg.config["tree_panel"]["show"] is False
    assert ws.dpg.config["control_panel"]["show"] is True
    assert ws.dpg.config["control_panel"]["width"] >= studio_layout.MIN_PANEL_W


def test_side_toggle_pins_a_column_and_reflows_inside_the_client():
    ws = _workspace()
    ws.dpg.get_viewport_client_width = lambda: 1024
    ws.dpg.get_viewport_client_height = lambda: 576
    ws._geo = studio_layout.compute_geometry(1600, 1000)
    ws._layout_now()
    ws._toggle_side("tree")
    assert ws._side_pref == "tree"
    assert ws._layout_dirty is True
    ws._layout_now()
    assert ws.dpg.config["tree_panel"]["show"] is True
    assert ws.dpg.config["control_panel"]["show"] is False
    ws._toggle_side("tree")   # second press returns to auto
    assert ws._side_pref == "auto"
    ws._layout_now()
    assert ws.dpg.config["tree_panel"]["show"] is False
    assert ws.dpg.config["control_panel"]["show"] is True


def test_side_toggle_row_is_hidden_on_a_wide_layout():
    ws = _workspace()
    ws._geo = studio_layout.compute_geometry(2000, 1100)
    ws._layout_now()
    assert ws.dpg.config["side_toggle_row"]["show"] is False
    ws.dpg.get_viewport_client_width = lambda: 1024
    ws.dpg.get_viewport_client_height = lambda: 576
    ws._layout_dirty = True
    ws._layout_now()
    assert ws.dpg.config["side_toggle_row"]["show"] is True


def test_menu_bar_band_keeps_every_window_below_the_menu():
    ws = _workspace()
    ws.view_windows["tracker_left"] = True
    ws.view_windows["scanner_camera"] = True
    ws._layout_now()
    arrangement = ws._arrangement
    band = studio_layout.MENU_BAR_HEIGHT
    assert arrangement.app_top == band
    assert ws.dpg.config["studio_main"]["pos"] == [0, band]
    # Workspace + strip must fit inside the client area, band included.
    client_h = ws._viewport_client()[1]
    assert band + arrangement.app_h <= client_h
    for _name, (left, top) in arrangement.previews.items():
        assert top >= band
        assert top + ws._preview_size()[1] <= client_h
        assert left >= 0


def test_menu_bar_height_prefers_the_live_measurement():
    class _Measuring(_RichDpg):
        def get_item_rect_size(self, tag):
            return (1200, 48) if tag == "studio_menu_bar" else (0, 0)

    ws = _workspace()
    ws.dpg = _Measuring()
    assert ws._menu_bar_height() == 48
    ws.dpg = _RichDpg()
    assert ws._menu_bar_height() == studio_layout.MENU_BAR_HEIGHT


def test_resize_callback_only_flags_and_pump_applies_it():
    ws = _workspace()
    ws._geo = studio_layout.compute_geometry(1600, 1000)
    ws._layout_dirty = False
    ws._pending_keys = []
    ws._pending_part_path = None
    ws._kin_demo = False
    ws._layout_now = lambda: setattr(ws, "_applied", True)
    ws._on_viewport_resize()
    assert ws._layout_dirty is True
    assert getattr(ws, "_applied", False) is False, "no work inside the callback"
    ws._last_layout_tick = 0.0
    ws.pump()
    assert ws._applied is True


def test_help_menu_opens_a_real_window():
    ws = _workspace()
    ws._help_open = False
    ws._show_help()
    assert ws._help_open is True
    assert ws.dpg.config["help_window"]["show"] is True
    ws._show_help()
    assert ws._help_open is False
    assert ws.dpg.config["help_window"]["show"] is False


def test_hotkeys_are_queued_and_dispatched_from_pump():
    ws = _workspace()
    ws._pending_keys = []
    calls = []
    ws._on_replan_clicked = lambda: calls.append("replan")
    ws._on_hotkey(None, None, "replan")
    assert calls == [], "the key callback must not run the command itself"
    ws.pump()
    assert calls == ["replan"]


# ---------------------------------------------------------------------------
# Enum combos: Chinese labels over wire values
# ---------------------------------------------------------------------------
def test_enum_combos_show_chinese_labels_but_keep_wire_values():
    for table, values in (
        (studio_gui._FIDELITY_LABELS, studio_state.FIDELITY_LEVELS),
        (studio_gui._SENSOR_LABELS, studio_state.SENSOR_TYPES),
    ):
        assert set(table) == set(values), "every enum value needs a label"
        for value in values:
            label = studio_gui._display_label(table, value)
            assert label != value, "the raw enum leaked into the UI"
            assert studio_gui._wire_value(table, label) == value
    # An unknown value must pass through instead of being dropped.
    assert studio_gui._display_label(studio_gui._SENSOR_LABELS, "x") == "x"
    assert studio_gui._wire_value(studio_gui._SENSOR_LABELS, "x") == "x"


def test_status_line_shows_the_chinese_fidelity_label():
    ws = _workspace()
    ws.state.fidelity = "high"
    ws._refresh_labels()
    assert "档位 高" in ws.dpg.values["studio_status"]
    assert ws.dpg.values["combo_fidelity"] == "高"


# ---------------------------------------------------------------------------
# Sensor previews must not photograph their own housing
# ---------------------------------------------------------------------------
class _FakeScene:
    def __init__(self, names=()):
        self.geoms = {name: f"geo:{name}" for name in names}

    def has_geometry(self, name):
        return name in self.geoms

    def remove_geometry(self, name):
        self.geoms.pop(name, None)

    def add_geometry(self, name, geometry, material):
        self.geoms[name] = geometry


def test_sensor_preview_hides_only_its_own_props_and_restores_them():
    ws = _workspace()
    names = ("tracker_body_0", "tracker_lens_0_l", "scanner_body", "__grid__")
    scene = _FakeScene(names)
    ws.renderer = type("_R", (), {"scene": scene})()
    ws._added_props = {name: (f"geo:{name}", f"mat:{name}") for name in names}

    hidden = ws._hide_props("tracker_")
    assert sorted(hidden) == ["tracker_body_0", "tracker_lens_0_l"]
    assert set(scene.geoms) == {"scanner_body", "__grid__"}

    ws._restore_props(hidden)
    assert set(scene.geoms) == set(names)
    assert scene.geoms["tracker_body_0"] == "geo:tracker_body_0"


def test_hiding_props_is_a_no_op_without_a_scene_or_a_prefix():
    ws = _workspace()
    assert ws._hide_props(None) == []
    ws.renderer = type("_R", (), {})()          # no .scene at all
    assert ws._hide_props("tracker_") == []
    ws._restore_props(["tracker_body_0"])       # must not raise
    assert ws._hide_props("") == []


def test_view_tab_no_longer_duplicates_the_scene_tree():
    """图层显隐的唯一入口是左侧场景树；视图页不再重复一份。

    视图页曾与树逐行重复同一组图层复选框——两份状态只会互相矛盾。
    现在视图页只保留树没有的能力（诊断着色、Tracker 叠加、预览布局）。
    """
    ws = _workspace()
    ws._build_view_tab()
    tags = set(ws.dpg.callbacks)
    assert not any(tag.startswith("layer_chk_") for tag in tags)
    assert not any(tag.startswith("btn_layer_group_") for tag in tags)
    # 场景树仍然是每一层图层的开关入口（tree_chk_<节点>）。
    tree_layers = {layer for _node, _label, layer in studio_state.SCENE_TREE if layer}
    assert set(studio_state._LAYER_NAMES) == tree_layers
    # 诊断着色开关保留在视图页。
    assert "chk_scan_reason_colors" in tags


def test_teach_pendant_sliders_and_ik_fields_are_legible():
    """The slider text used to sit under the grab and read as "0("."""
    ws = _workspace()
    # The six sliders live in the always-visible band, not in the 运动学 tab:
    # that band is what keeps a joint one drag away from any tab.
    ws._build_joint_dock(ws._geometry())
    ws._build_kinematics_tab()
    for index in range(len(ws.state.joint_angles)):
        assert ws.dpg.kwargs[f"kin_joint_{index}"]["format"] == ""
    # Six IK rows, each a full-width labelled field (three-per-row got
    # squeezed to ~30 px and clipped every value). The field shrinks below the
    # design width on a narrow panel, but never below a readable minimum, and
    # label + gap + field always fits inside the control column.
    label_w, field_w = ws._row_widths()
    geo = ws._geometry()
    assert label_w + 6 + field_w <= int(geo.panel_w) - 56
    assert field_w >= 120
    for tag in (
        "kin_ik_x",
        "kin_ik_y",
        "kin_ik_z",
        "kin_ik_roll",
        "kin_ik_pitch",
        "kin_ik_yaw",
    ):
        assert ws.dpg.kwargs[tag]["width"] == field_w


def test_disabled_controls_are_greyed_out_not_just_clickless():
    """DPG's enabled=False swallows input but keeps the accent-blue fill."""
    ws = _workspace()
    ws._set_disabled_look("btn_play", True)
    assert ws.dpg.themes["btn_play"] == studio_gui._DISABLED_THEME
    ws._set_disabled_look("btn_play", False)
    assert ws.dpg.themes["btn_play"] == 0


def test_no_station_greys_transport_and_playback_refuses_to_start():
    ws = _workspace()
    ws.state.station_count = 0
    ws.state.station_index = -1
    ws._sync_action_states()
    for tag in ("btn_prev_station", "btn_next_station", "btn_play"):
        assert ws.dpg.themes[tag] == studio_gui._DISABLED_THEME
    # The grey look has to be backed by a real guard, because DearPyGui cannot
    # render an item theme on a disabled widget.
    ws._playing = False
    ws._toggle_playback()
    assert ws._playing is False
    assert "无法回放" in ws.dpg.values["studio_hint"]

    ws.state.station_count = 2
    ws.state.station_index = 0
    ws._sync_action_states()
    assert ws.dpg.themes["btn_play"] == 0
    ws._toggle_playback()
    assert ws._playing is True


def test_double_click_resets_the_camera_only_over_the_3d_view():
    ws = _workspace()
    calls = []
    ws._on_reset_view = lambda: calls.append("reset")
    ws._pending_keys = []
    ws._on_scene_double_click()
    assert calls == [], "the callback must only queue the request"

    ws._in_scene = lambda x, y: False
    ws.dpg.mouse = (500.0, 600.0)
    ws.pump()
    assert calls == [], "a double-click on the tree/sliders must not move the camera"

    ws._in_scene = lambda x, y: True
    ws._on_scene_double_click()
    ws.pump()
    assert calls == ["reset"]


# ---------------------------------------------------------------------------
# Overlap guards (second audit)
# ---------------------------------------------------------------------------
def test_a_short_wide_client_never_overlaps_the_strip_and_the_workspace():
    """2560x1080 with four previews used to overlap by 27 px.

    The strip branch took ``available_h - strip_h`` and handed it straight to
    ``compute_geometry``, which raises its own height to the 596 px minimum --
    so the main window grew past the strip and covered the status bar.
    """
    client_w, client_h = 2406, 1015
    arrangement = studio_layout.arrange_workspace(
        client_w, client_h, list(studio_layout.PREVIEW_ORDER), reserve_top=34
    )
    geometry = studio_layout.compute_geometry(arrangement.app_w, arrangement.app_h)

    assert geometry.window_h <= arrangement.app_h
    if arrangement.mode == "bottom":
        strip_top = min(pos[1] for pos in arrangement.previews.values())
        assert arrangement.app_top + geometry.window_h <= strip_top


def test_a_wall_taller_than_the_client_falls_back_to_float():
    """The right-hand wall used to run off the bottom of a short client."""
    arrangement = studio_layout.arrange_workspace(
        2220, 700, list(studio_layout.PREVIEW_ORDER)
    )

    assert arrangement.mode == "float"
    for _name, (x, y) in arrangement.previews.items():
        assert x >= 0.0
        assert y >= 0.0


def test_float_wall_keeps_its_rows_apart_when_it_fits_on_screen():
    """Per-window clamping collapsed row 2 onto row 1 when the wall fit.

    Clamping is only needed when the wall is larger than the screen; otherwise
    the whole wall is shifted into view and the 2x2 layout survives.
    """
    arrangement = studio_layout.arrange_workspace(
        1600, 1000, list(studio_layout.PREVIEW_ORDER)
    )

    assert arrangement.mode == "float"
    sizes = studio_layout.PREVIEW_WINDOW
    first_x, first_y = arrangement.previews[studio_layout.PREVIEW_ORDER[0]]
    third_x, third_y = arrangement.previews[studio_layout.PREVIEW_ORDER[2]]
    assert third_y - first_y == sizes[1] + studio_layout.GAP
    assert third_x == first_x
