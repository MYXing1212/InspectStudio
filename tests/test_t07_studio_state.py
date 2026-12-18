"""T07: ribbon state transitions (no GUI, no planner)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.studio_state import (  # noqa: E402
    ARM_PART_NODES,
    FIDELITY_LEVELS,
    RIBBON_TABS,
    SCENE_TREE,
    SENSOR_TYPES,
    VIEW_NAMES,
    StudioState,
    apply_action,
    selected_layer,
    tree_group_visible,
    tree_node_visible,
)


def test_initial_state_is_consistent():
    state = StudioState(station_count=3)
    assert state.fidelity == "mid"
    assert state.sensor == SENSOR_TYPES[0]
    assert state.station_count == 3
    assert state.station_index == -1
    assert set(state.layers.values()) == {True}
    assert set(state.views.values()) == {False}
    assert not state.dirty_parameters


def test_station_wraps_and_handles_empty_scene():
    state = StudioState(station_count=3, station_index=0)
    assert apply_action(state, {"kind": "station", "value": 1}) == "station:1"
    assert apply_action(state, {"kind": "station", "value": 1}) == "station:2"
    assert apply_action(state, {"kind": "station", "value": 1}) == "station:0"
    assert apply_action(state, {"kind": "station", "value": -1}) == "station:2"
    assert apply_action(StudioState(), {"kind": "station", "value": 1}) == "station:none"


def test_layer_and_view_toggles():
    state = StudioState()
    assert apply_action(state, {"kind": "layer", "name": "heatmap", "value": False}) == "layer:heatmap:off"
    assert state.layers["heatmap"] is False
    assert apply_action(state, {"kind": "view", "name": VIEW_NAMES[0]}) == f"view:{VIEW_NAMES[0]}:open"
    assert state.views[VIEW_NAMES[0]] is True
    assert apply_action(state, {"kind": "view", "name": VIEW_NAMES[0], "value": False}) == f"view:{VIEW_NAMES[0]}:closed"


def test_tab_switch_is_recorded():
    state = StudioState()
    for tab in RIBBON_TABS:
        assert apply_action(state, {"kind": "tab", "value": tab}) == f"tab:{tab}"
        assert state.active_tab == tab
    assert apply_action(state, {"kind": "tab", "value": "不存在"}) == "ignored:tab"


def test_planning_parameters_are_pending_until_confirmed():
    state = StudioState()
    assert apply_action(state, {"kind": "fidelity", "value": "high"}) == "fidelity:pending:high"
    assert state.fidelity == "high" and state.dirty_parameters
    assert apply_action(state, {"kind": "target_coverage", "value": 0.75}) == "target_coverage:0.750"
    assert apply_action(state, {"kind": "safety_margin", "value": 12.5}) == "safety_margin:12.5"
    assert apply_action(state, {"kind": "confirm"}) == "confirm"
    assert state.dirty_parameters is False


def test_parameter_clamping_and_invalid_actions():
    state = StudioState()
    apply_action(state, {"kind": "playback_speed", "value": 99.0})
    assert state.playback_speed == 4.0
    apply_action(state, {"kind": "tracker_n_min", "value": -5})
    assert state.tracker_n_min == 3
    assert apply_action(state, {"kind": "fidelity", "value": "ultra"}) == "ignored:fidelity"
    assert apply_action(state, {"kind": "sensor", "value": "unknown"}) == "ignored:sensor"
    assert apply_action(state, {"kind": "bogus"}) == "ignored:bogus"
    assert apply_action(state, {"kind": "fidelity", "value": FIDELITY_LEVELS[0]}) == "fidelity:pending:low"


def test_snapshot_is_json_serialisable():
    import json

    state = StudioState(station_count=2, station_index=1, urdf_link_count=7)
    blob = json.dumps(state.to_dict(), sort_keys=True)
    restored = json.loads(blob)
    assert restored["station_index"] == 1
    assert restored["urdf_link_count"] == 7
    assert set(restored["views"]) == set(VIEW_NAMES)


def test_scene_tree_catalogue_is_well_formed():
    ids = [item[0] for item in SCENE_TREE]
    assert len(ids) == len(set(ids)), "tree node ids must be unique"
    layer_names = set(StudioState().layers)
    for _id, label, layer in SCENE_TREE:
        assert label, "every node needs a label"
        assert not layer or layer in layer_names, f"unknown layer {layer}"
    # The tree moved out of the ribbon into a permanent side panel.
    assert "场景树" not in RIBBON_TABS
    assert "sensor_scanner" in ids


def test_tree_visibility_action_drives_layer_and_selection_maps_to_layer():
    state = StudioState()
    assert apply_action(state, {"kind": "tree_visibility", "name": "scene_workpiece", "value": False}) == "tree_visibility:scene_workpiece:off"
    assert state.layers["workpiece"] is False
    # The arm rows no longer collapse into one switch: arm_tool is the mounted
    # Scanner's layer, while arm_base / arm_links keep a per-part switch on top
    # of the shared "arm" layer.  Hiding one part must not hide the whole arm.
    assert apply_action(state, {"kind": "tree_visibility", "name": "arm_tool", "value": False}) == "tree_visibility:arm_tool:off"
    assert state.layers["scanner"] is False
    assert state.layers["arm"] is True
    assert apply_action(state, {"kind": "tree_visibility", "name": "arm_base", "value": False}) == "tree_visibility:arm_base:off"
    assert state.arm_parts["arm_base"] is False
    assert state.layers["arm"] is True
    assert tree_node_visible(state, "arm_base") is False
    assert tree_node_visible(state, "arm_links") is True
    assert tree_node_visible(state, "arm_tool") is False
    # The master layer remains the gate that hides the whole arm.
    apply_action(state, {"kind": "layer", "name": "arm", "value": False})
    assert tree_node_visible(state, "arm_links") is False
    assert apply_action(state, {"kind": "tree_visibility", "name": "arm_links", "value": True}) == "tree_visibility:arm_links:on"
    assert state.layers["arm"] is True
    assert tree_node_visible(state, "arm_links") is True
    assert apply_action(state, {"kind": "tree_visibility", "name": "root_arm", "value": False}) == "ignored:tree_visibility"
    assert tree_group_visible(state, "root_arm") is False
    assert set(ARM_PART_NODES) == {"arm_base", "arm_links"}

    apply_action(state, {"kind": "select", "name": "scene_heatmap"})
    assert state.selected == "scene_heatmap"
    assert selected_layer(state) == "heatmap"
    assert apply_action(state, {"kind": "select", "name": "not_a_node"}) == "ignored:select"
    apply_action(state, {"kind": "select", "name": ""})
    assert selected_layer(state) == ""


def test_joint_home_clamps_zero_into_effective_limits():
    """A URDF axis that starts above zero must not be homed outside its box."""
    import math

    state = StudioState()
    # Axis 2 has a lower bound above zero; homing used to drive it to 0.
    state.joint_limits = [(-math.pi, math.pi), (0.1, 2.0), (-1.0, 1.0)]
    state.joint_angles = [0.5, 0.8, -0.2]
    assert apply_action(state, {"kind": "joint_home"}) == "joint_home"
    assert state.joint_angles[0] == 0.0
    assert state.joint_angles[1] == 0.1   # clamped to the lower bound, not 0
    assert state.joint_angles[2] == 0.0
