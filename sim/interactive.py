# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure interaction state for the Open3D viewer (no Open3D import).

The interactive window must stay testable on a head-less build machine. All
mutable state -- layer visibility, station playback, view presets and fidelity
requests -- lives here as plain data with deterministic transitions. The GUI
layer only translates a key press into an :func:`apply_action` call and mirrors
the resulting state into geometry; it never makes a decision of its own.

Key codes are GLFW values (the same integers ``VisualizerWithKeyCallback``
receives), kept as literals so this module imports without any GUI dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "FIDELITY_LEVELS",
    "KEY_ACTIONS",
    "LOGICAL_LAYERS",
    "VIEW_PRESETS",
    "InteractiveState",
    "action_for_key",
    "apply_action",
    "layer_group",
    "station_indices",
]

#: Logical layer groups exposed to the operator. They map onto one or more
#: concrete geometry layers in ``sim.visualizer`` (see ``LAYER_GROUPS`` there).
LOGICAL_LAYERS: Tuple[str, ...] = (
    "workpiece",
    "obstacles",
    "arm",
    "tracker",
    "markers",
    "heatmap",
    "path",
    "stations",
)

#: Fidelity tiers, ordered low -> high. Kept in sync with
#: ``config.FIDELITY_LEVELS`` without importing that module.
FIDELITY_LEVELS: Tuple[str, ...] = ("low", "mid", "high")

#: Named layer combinations. ``overview`` is the full scene, the other two
#: de-clutter it for a specific question ("where did we measure?" / "where did
#: the robot go?"). A preset is a *view* choice; it never changes a verdict.
VIEW_PRESETS: Dict[str, Tuple[str, ...]] = {
    "overview": LOGICAL_LAYERS,
    "coverage": ("workpiece", "obstacles", "markers", "heatmap", "stations"),
    "trajectory": ("workpiece", "obstacles", "arm", "path", "stations"),
}

# GLFW key codes (ASCII digits/letters + the few named keys we use).
_KEY_0, _KEY_9 = 48, 57  # '0' .. '9'
_KEY_A, _KEY_B, _KEY_H, _KEY_L, _KEY_M, _KEY_R = 65, 66, 72, 76, 77, 82
_KEY_LEFT, _KEY_RIGHT = 263, 262
_KEY_SPACE = 32
_KEY_F1, _KEY_F2, _KEY_F3 = 290, 291, 292

#: Key -> action mapping. Actions are ``(kind, argument)`` pairs consumed by
#: :func:`apply_action`. Digit 1-8 toggles the matching logical layer, '0'
#: flips all layers, arrows step stations, space toggles playback, R resets the
#: camera, F1/F2/F3 request a fidelity tier, H requests the help text.
KEY_ACTIONS: Dict[int, Tuple[str, str]] = {
    _KEY_0: ("layers", "all"),
    _KEY_0 + 1: ("layer", LOGICAL_LAYERS[0]),
}
# The dict literal above only pins digit 1; fill 2-8 from the ordered layer
# tuple so an accidental reorder of LOGICAL_LAYERS cannot desynchronise them.
for _index, _layer in enumerate(LOGICAL_LAYERS[1:], start=2):
    KEY_ACTIONS[_KEY_0 + _index] = ("layer", _layer)
KEY_ACTIONS.update(
    {
        _KEY_LEFT: ("station", "prev"),
        _KEY_RIGHT: ("station", "next"),
        _KEY_SPACE: ("playback", "toggle"),
        _KEY_R: ("view", "reset"),
        _KEY_F1: ("fidelity", FIDELITY_LEVELS[0]),
        _KEY_F2: ("fidelity", FIDELITY_LEVELS[1]),
        _KEY_F3: ("fidelity", FIDELITY_LEVELS[2]),
        _KEY_H: ("view", "help"),
        # Lower-case aliases: Open3D reports plain ASCII for unshifted keys on
        # some platforms, so accept both cases for the letter commands.
        _KEY_A + 32: ("layers", "all"),
        _KEY_R + 32: ("view", "reset"),
        _KEY_H + 32: ("view", "help"),
        _KEY_L + 32: ("fidelity", "low"),
        _KEY_M + 32: ("fidelity", "mid"),
        _KEY_B + 32: ("fidelity", "high"),
    }
)


@dataclass
class InteractiveState:
    """All mutable state of one interactive viewing session.

    Attributes:
        layers: Logical group name -> currently visible. Keys are normalised in
            :meth:`__post_init__` (unknown keys dropped, missing ones default to
            visible) so a partially built dict can never hide a whole layer by
            accident.
        station_index: Index into the measurement-station list, ``-1`` when no
            station is selected.
        station_count: Number of measurement stations. Clamped on assignment.
        playing: Whether animation playback advances the station.
        view_preset: Name of the active named layer combination.
        fidelity_level: Tier the currently displayed planning result was built
            with. Changed only by :meth:`confirm_fidelity`, never by a request.
        pending_fidelity: Tier requested via a key, awaiting the replan callback.
        fidelity_applied: Whether the last requested tier was actually applied.
            ``False`` means the viewer is still showing the previous tier; the
            GUI must say so instead of implying the switch succeeded.
        last_action: Human-readable description of the last accepted action.
    """

    layers: Dict[str, bool] = field(default_factory=dict)
    station_index: int = -1
    station_count: int = 0
    playing: bool = False
    view_preset: str = "overview"
    fidelity_level: str = "mid"
    pending_fidelity: Optional[str] = None
    fidelity_applied: bool = True
    last_action: str = ""

    def __post_init__(self) -> None:
        normalised = {name: bool(self.layers.get(name, True)) for name in LOGICAL_LAYERS}
        self.layers = normalised
        self.station_count = max(0, int(self.station_count))
        self._clamp_station()
        if self.view_preset not in VIEW_PRESETS:
            self.view_preset = "overview"

    def _clamp_station(self) -> None:
        if self.station_count == 0:
            self.station_index = -1
            return
        if self.station_index < 0:
            self.station_index = -1
        else:
            self.station_index = min(int(self.station_index), self.station_count - 1)

    def set_station_count(self, count: int) -> None:
        """Updates the station population, keeping the selection in range."""
        self.station_count = max(0, int(count))
        self._clamp_station()

    def visible_layers(self) -> Tuple[str, ...]:
        """Returns visible logical groups in the canonical order."""
        return tuple(name for name in LOGICAL_LAYERS if self.layers[name])

    def toggle_layer(self, name: str) -> bool:
        """Flips one logical layer. Unknown names are rejected (fail-closed)."""
        if name not in self.layers:
            return False
        self.layers[name] = not self.layers[name]
        self.view_preset = "custom"
        return True

    def set_all_layers(self, visible: Optional[bool] = None) -> bool:
        """Shows all layers, or flips them when ``visible`` is ``None``."""
        target = (not any(self.layers.values())) if visible is None else bool(visible)
        for name in LOGICAL_LAYERS:
            self.layers[name] = target
        self.view_preset = "custom"
        return True

    def apply_preset(self, name: str) -> bool:
        """Applies a named layer combination. Unknown names are rejected."""
        members = VIEW_PRESETS.get(name)
        if members is None:
            return False
        for layer in LOGICAL_LAYERS:
            self.layers[layer] = layer in members
        self.view_preset = name
        return True

    def next_station(self) -> int:
        """Advances one station, wrapping; ``-1`` when there are none."""
        if self.station_count == 0:
            self.station_index = -1
        elif self.station_index < 0:
            self.station_index = 0
        else:
            self.station_index = (self.station_index + 1) % self.station_count
        return self.station_index

    def prev_station(self) -> int:
        """Steps one station back, wrapping; ``-1`` when there are none."""
        if self.station_count == 0:
            self.station_index = -1
        elif self.station_index <= 0:
            self.station_index = self.station_count - 1
        else:
            self.station_index = (self.station_index - 1) % self.station_count
        return self.station_index

    def set_playing(self, playing: bool) -> None:
        # Starting playback with no selection must select the first station,
        # whether the caller uses this setter or toggle_playing().
        self.playing = bool(playing)
        if self.playing and self.station_index < 0 and self.station_count:
            self.station_index = 0

    def toggle_playing(self) -> bool:
        self.set_playing(not self.playing)
        return self.playing

    def request_fidelity(self, level: str) -> bool:
        """Records a tier request. The tier is not applied until confirmed."""
        if level not in FIDELITY_LEVELS:
            return False
        self.pending_fidelity = level
        self.fidelity_applied = False
        return True

    def confirm_fidelity(self) -> bool:
        """Applies a pending request. Returns ``False`` if there was none."""
        if self.pending_fidelity is None:
            return False
        self.fidelity_level = self.pending_fidelity
        self.pending_fidelity = None
        self.fidelity_applied = True
        return True

    def reject_fidelity(self) -> None:
        """Discards a pending request; the displayed tier stays unchanged."""
        self.pending_fidelity = None
        self.fidelity_applied = False

    def set_fidelity_display(self, level: str) -> None:
        """Sets the displayed tier after a successful replan.

        Unlike :meth:`confirm_fidelity`, this is for the initial load and for a
        callback that already returned data built at ``level``.
        """
        if level in FIDELITY_LEVELS:
            self.fidelity_level = level
            self.pending_fidelity = None
            self.fidelity_applied = True

    def to_dict(self) -> Dict[str, object]:
        """Stable, JSON-serialisable snapshot for reports and assertions."""
        return {
            "layers": {name: self.layers[name] for name in LOGICAL_LAYERS},
            "station_index": self.station_index,
            "station_count": self.station_count,
            "playing": self.playing,
            "view_preset": self.view_preset,
            "fidelity_level": self.fidelity_level,
            "pending_fidelity": self.pending_fidelity,
            "fidelity_applied": self.fidelity_applied,
            "last_action": self.last_action,
        }


def action_for_key(key: int) -> Optional[Tuple[str, str]]:
    """Maps a GLFW key code to an action; ``None`` for an unbound key."""
    return KEY_ACTIONS.get(int(key))


def apply_action(state: InteractiveState, action: Sequence[str]) -> str:
    """Applies an ``(kind, argument)`` action and returns a stable description.

    The description is used for the on-screen status line and asserted by
    tests; it is deliberately a short ASCII token such as
    ``"layer:heatmap:off"`` rather than a localised sentence.
    Unknown kinds/arguments are consumed without changing state and reported as
    ``"ignored:<kind>"`` so a stale key binding is visible instead of silent.
    """
    if len(action) != 2:
        return "ignored:shape"
    kind, argument = str(action[0]), str(action[1])

    if kind == "layer":
        if state.toggle_layer(argument):
            state.last_action = f"layer:{argument}:{'on' if state.layers[argument] else 'off'}"
        else:
            state.last_action = f"ignored:layer:{argument}"
    elif kind == "layers":
        if argument == "all":
            state.set_all_layers()
            state.last_action = "layers:all:on" if all(state.layers.values()) else "layers:all:off"
        else:
            state.last_action = f"ignored:layers:{argument}"
    elif kind == "station":
        if argument == "next":
            state.last_action = f"station:{state.next_station()}"
        elif argument == "prev":
            state.last_action = f"station:{state.prev_station()}"
        else:
            state.last_action = f"ignored:station:{argument}"
        state.playing = False  # manual stepping takes over from playback
    elif kind == "playback":
        if argument == "toggle":
            state.last_action = f"playback:{'on' if state.toggle_playing() else 'off'}"
        else:
            state.last_action = f"ignored:playback:{argument}"
    elif kind == "view":
        if argument == "reset":
            state.last_action = "view:reset"
        elif argument == "help":
            state.last_action = "view:help"
        elif state.apply_preset(argument):
            state.last_action = f"view:{argument}"
        else:
            state.last_action = f"ignored:view:{argument}"
    elif kind == "fidelity":
        if state.request_fidelity(argument):
            state.last_action = f"fidelity:request:{argument}"
        else:
            state.last_action = f"ignored:fidelity:{argument}"
    else:
        state.last_action = f"ignored:{kind}"
    return state.last_action


def station_frames_for_report(state: InteractiveState) -> Mapping[str, object]:
    """Returns the small station-selection block used by the viewer status."""
    return {
        "index": state.station_index,
        "count": state.station_count,
        "playing": state.playing,
    }


#: Concrete geometry layer -> logical group. Anything not listed falls back to
#: the prefix before the first underscore (e.g. ``obstacle_3`` -> ``obstacles``
#: is special-cased because the singular/plural differs).
_LAYER_GROUP_OVERRIDES: Dict[str, str] = {
    "workpiece": "workpiece",
    "arm_skeleton": "arm",
    "tracker_cameras": "tracker",
    "markers_visible": "markers",
    "markers_invisible": "markers",
    "coverage_heatmap": "heatmap",
    "path": "path",
    "path_collision": "path",
    "stations_axis_0": "stations",
    "stations_axis_1": "stations",
    "stations_axis_2": "stations",
}


def layer_group(name: str) -> str:
    """Maps a concrete geometry layer name onto a :data:`LOGICAL_LAYERS` group."""
    override = _LAYER_GROUP_OVERRIDES.get(name)
    if override is not None:
        return override
    if name.startswith("obstacle_"):
        return "obstacles"
    return name.split("_", 1)[0]


def station_indices(trajectory_payload: Mapping[str, Any]) -> List[int]:
    """Returns waypoint indices flagged as measurement stations.

    A malformed/missing ``waypoints`` entry is ignored rather than guessed: a
    wrong station list would make playback show the wrong robot pose.
    """
    result: List[int] = []
    for index, waypoint in enumerate(trajectory_payload.get("waypoints") or []):
        if isinstance(waypoint, Mapping) and bool(waypoint.get("is_measurement", False)):
            result.append(index)
    return result


def ordered_visible(names: Sequence[str], state: InteractiveState) -> List[str]:
    """Filters concrete geometry names by the active logical layer groups."""
    return [name for name in names if state.layers.get(layer_group(name), True)]
