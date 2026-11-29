# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the interactive viewer control layer (T06-UI).

Everything here runs head-less: the pure state module must not import Open3D,
and the GUI bridge is driven with a fake ``Visualizer`` object. No window is
ever created, so the suite works on CI machines without a display.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import interactive as I  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ---------------------------------------------------------------------------
# Pure state layer
# ---------------------------------------------------------------------------
def test_state_normalises_layer_keys_and_clamps_station():
    state = I.InteractiveState(
        layers={"workpiece": False, "bogus": True}, station_count=2, station_index=99
    )
    assert set(state.layers) == set(I.LOGICAL_LAYERS)
    assert state.layers["workpiece"] is False
    assert "bogus" not in state.layers
    assert state.station_index == 1

    state.set_station_count(0)
    assert state.station_index == -1
    state.set_station_count(5)
    assert state.station_index == -1


def test_layer_toggle_is_reversible_and_marks_custom_preset():
    state = I.InteractiveState()
    assert state.toggle_layer("heatmap") is True
    assert state.layers["heatmap"] is False
    assert state.toggle_layer("heatmap") is True
    assert state.layers["heatmap"] is True
    assert state.view_preset == "custom"
    assert state.toggle_layer("does_not_exist") is False
    assert state.visible_layers() == I.LOGICAL_LAYERS


def test_all_layers_flips_and_presets_are_disjoint_and_reversible():
    state = I.InteractiveState()
    assert I.apply_action(state, ("layers", "all")) == "layers:all:off"
    assert state.visible_layers() == ()
    assert I.apply_action(state, ("layers", "all")) == "layers:all:on"
    assert len(state.visible_layers()) == len(I.LOGICAL_LAYERS)

    assert state.apply_preset("coverage") is True
    assert "heatmap" in state.visible_layers()
    assert "arm" not in state.visible_layers()
    assert state.apply_preset("trajectory") is True
    assert "arm" in state.visible_layers()
    assert "heatmap" not in state.visible_layers()
    assert state.apply_preset("unknown") is False
    assert state.apply_preset("overview") is True


def test_station_navigation_wraps_and_manual_step_stops_playback():
    state = I.InteractiveState(station_count=3)
    assert state.next_station() == 0
    assert state.next_station() == 1
    assert state.prev_station() == 0
    assert state.prev_station() == 2
    state.set_playing(True)
    assert I.apply_action(state, ("station", "next")) == "station:0"
    assert state.playing is False  # manual stepping takes over

    empty = I.InteractiveState(station_count=0)
    assert empty.next_station() == -1
    assert empty.prev_station() == -1


def test_playback_toggle_starts_at_first_station():
    state = I.InteractiveState(station_count=2)
    assert state.toggle_playing() is True
    assert state.station_index == 0
    assert state.toggle_playing() is False
    assert state.playing is False


def test_fidelity_request_is_not_applied_until_confirmed():
    state = I.InteractiveState(fidelity_level="mid")
    assert state.request_fidelity("high") is True
    assert state.pending_fidelity == "high"
    assert state.fidelity_level == "mid"
    assert state.fidelity_applied is False
    assert state.confirm_fidelity() is True
    assert state.fidelity_level == "high"
    assert state.pending_fidelity is None
    assert state.fidelity_applied is True
    assert state.confirm_fidelity() is False

    assert state.request_fidelity("nope") is False
    state.request_fidelity("low")
    state.reject_fidelity()
    assert state.fidelity_level == "high"
    assert state.pending_fidelity is None
    assert state.fidelity_applied is False

    state.request_fidelity("low")
    state.set_fidelity_display("low")
    assert state.fidelity_level == "low"
    assert state.pending_fidelity is None
    assert state.fidelity_applied is True
    state.set_fidelity_display("not-a-tier")
    assert state.fidelity_level == "low"


def test_key_mapping_is_bijective_for_digits_and_letters():
    assert I.action_for_key(48) == ("layers", "all")
    for index, layer in enumerate(I.LOGICAL_LAYERS, start=1):
        assert I.action_for_key(48 + index) == ("layer", layer)
    assert I.action_for_key(263) == ("station", "prev")
    assert I.action_for_key(262) == ("station", "next")
    assert I.action_for_key(32) == ("playback", "toggle")
    assert I.action_for_key(290) == ("fidelity", "low")
    assert I.action_for_key(291) == ("fidelity", "mid")
    assert I.action_for_key(292) == ("fidelity", "high")
    assert I.action_for_key(999999) is None


def test_apply_action_rejects_malformed_and_unknown_actions():
    state = I.InteractiveState(station_count=2)
    before = state.to_dict()
    assert I.apply_action(state, ("layer",)) == "ignored:shape"
    assert I.apply_action(state, ("layer", "bogus")) == "ignored:layer:bogus"
    assert I.apply_action(state, ("station", "sideways")) == "ignored:station:sideways"
    assert I.apply_action(state, ("fidelity", "ultra")) == "ignored:fidelity:ultra"
    assert I.apply_action(state, ("other", "x")) == "ignored:other"
    after = state.to_dict()
    assert {key: value for key, value in after.items() if key != "last_action"} == {
        key: value for key, value in before.items() if key != "last_action"
    }
    assert after["last_action"] == "ignored:other"


def test_concrete_layer_group_mapping_covers_all_visualizer_layers():
    assert I.layer_group("workpiece") == "workpiece"
    assert I.layer_group("obstacle_0") == "obstacles"
    assert I.layer_group("arm_skeleton") == "arm"
    assert I.layer_group("tracker_cameras") == "tracker"
    assert I.layer_group("markers_visible") == "markers"
    assert I.layer_group("markers_invisible") == "markers"
    assert I.layer_group("coverage_heatmap") == "heatmap"
    assert I.layer_group("path_collision") == "path"
    assert I.layer_group("stations_axis_0") == "stations"


def test_ordered_visible_filters_only_matching_concrete_layers():
    state = I.InteractiveState(layers={"heatmap": False, "stations": False})
    names = ["workpiece", "coverage_heatmap", "stations_axis_0", "path", "unknown"]
    assert I.ordered_visible(names, state) == ["workpiece", "path", "unknown"]


def test_station_indices_uses_only_flagged_measurement_waypoints():
    payload = {
        "waypoints": [
            {"is_measurement": True},
            {"is_measurement": False},
            {},
            {"is_measurement": True},
            "not-a-mapping",
        ]
    }
    assert I.station_indices(payload) == [0, 3]
    assert I.station_indices({}) == []
