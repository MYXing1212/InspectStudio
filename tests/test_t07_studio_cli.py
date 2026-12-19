"""T07: CLI wiring for the ribbon Studio workspace."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_studio import cli  # noqa: E402
from inspect_studio.config import default_config_dir, load_config  # noqa: E402


def _args(*extra):
    return cli.build_parser().parse_args(["run", *extra])


def test_parser_exposes_studio_flags_with_safe_defaults():
    args = _args()
    assert args.studio is False
    assert args.urdf is None
    assert args.views == []
    configured = _args(
        "--studio",
        "--urdf",
        "configs/demo_arm.urdf",
        "--views",
        "tracker_left",
        "scanner_camera",
    )
    assert configured.studio is True
    assert configured.urdf == "configs/demo_arm.urdf"
    assert configured.views == ["tracker_left", "scanner_camera"]


def test_studio_payload_mirrors_the_interactive_contract():
    frame = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    class Scenario:
        dataset = {"markers": {"ids": []}, "workpiece": {"vertices": []}}

        def link_frames(self, _joint_angles):
            return [frame]

    scenario = Scenario()
    trajectory = SimpleNamespace(
        waypoints=[SimpleNamespace(q=[0.0] * 6, is_measurement=True)],
        to_json=lambda: json.dumps({"measurement_station_count": 1}),
    )
    coverage = SimpleNamespace(to_json=lambda: json.dumps({"global_coverage": 1.0}))
    args = _args("--sensor", "multi_line_structured_light")
    config = load_config(default_config_dir())
    payload = cli._studio_payload(
        args, config, scenario, trajectory, coverage, {"visible_ids": ["m0"]}, "high"
    )
    assert payload["fidelity_level"] == "high"
    assert payload["sensor"] == "multi_line_structured_light"
    assert payload["link_frames"] == [frame]
    assert len(payload["station_link_frames"]) == 1
    assert payload["marker_visibility"] == {"visible_ids": ["m0"]}
    assert payload["coverage_payload"]["global_coverage"] == 1.0


def test_studio_payload_carries_the_parameters_the_first_plan_used():
    """The ribbon must start from the real plan parameters, not invented ones.

    Otherwise the first F5 replan sends the widget defaults back and silently
    overwrites `--target-coverage` and `robot.collision.safety_margin_mm`.
    """
    frame = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    class Scenario:
        dataset = {"markers": {"ids": []}, "workpiece": {"vertices": []}}

        def link_frames(self, _joint_angles):
            return [frame]

    trajectory = SimpleNamespace(
        waypoints=[SimpleNamespace(q=[0.0] * 6, is_measurement=True)],
        to_json=lambda: json.dumps({"measurement_station_count": 1}),
    )
    coverage = SimpleNamespace(to_json=lambda: json.dumps({"global_coverage": 1.0}))
    config = load_config(default_config_dir())
    args = _args("--target-coverage", "0.85")

    payload = cli._studio_payload(
        args, config, Scenario(), trajectory, coverage, {}, "mid"
    )
    parameters = payload["parameters"]

    assert parameters["target_coverage"] == 0.85
    assert parameters["safety_margin_mm"] == config.safety_margin_mm()
    assert parameters["sensor"] == "area_structured_light"
    assert isinstance(parameters["tracker_n_min"], int)
    assert isinstance(parameters["occlusion"], bool)


def test_studio_replan_translates_ribbon_parameters(monkeypatch):
    captured = {}

    def fake_replan(args, level):
        captured["args"] = args
        captured["level"] = level
        return {"fidelity_level": level, "marker_visibility": {}}

    monkeypatch.setattr(cli, "_replan_payload", fake_replan)
    args = _args("--set", "robot.collision.safety_margin_mm=5")
    params = {
        "fidelity": "high",
        "sensor": "multi_line_structured_light",
        "target_coverage": 0.8,
        "safety_margin_mm": 9.5,
        "tracker_n_min": 6,
    }
    result = cli._studio_replan(args, params)
    assert result["fidelity_level"] == "high"
    assert captured["level"] == "high"
    assert captured["args"].target_coverage == 0.8
    assert captured["args"].sensor == "multi_line_structured_light"
    assert "robot.collision.safety_margin_mm=9.5" in captured["args"].overrides
    assert "fidelity.levels.high.tracker_n_min=6" in captured["args"].overrides
    assert "robot.collision.safety_margin_mm=5" in captured["args"].overrides


def test_studio_replan_retries_without_tracker_override(monkeypatch):
    attempts = []

    def fake_replan(args, level):
        attempts.append(list(args.overrides))
        if len(attempts) == 1:
            raise cli.CliError("CONFIG_INVALID", "unknown fidelity key")
        return {"fidelity_level": level}

    monkeypatch.setattr(cli, "_replan_payload", fake_replan)
    result = cli._studio_replan(
        _args(),
        {"fidelity": "mid", "safety_margin_mm": 3.0, "tracker_n_min": 5},
    )
    assert result == {"fidelity_level": "mid"}
    assert len(attempts) == 2
    assert any("tracker_n_min" in item for item in attempts[0])
    assert not any("tracker_n_min" in item for item in attempts[1])


def test_studio_replan_forwards_the_occlusion_switch(monkeypatch):
    """「启用遮挡判据」 marked the plan dirty but never reached the planner."""
    attempts = []

    def fake_replan(args, level):
        attempts.append(list(args.overrides))
        if len(attempts) == 1:
            raise cli.CliError("CONFIG_INVALID", "unknown fidelity key")
        return {"fidelity_level": level}

    monkeypatch.setattr(cli, "_replan_payload", fake_replan)
    cli._studio_replan(
        _args(),
        {"fidelity": "low", "safety_margin_mm": 3.0, "tracker_n_min": 5,
         "occlusion": False},
    )
    assert "fidelity.levels.low.occlusion.enabled=false" in attempts[0]
    # The tracker-key fallback must not drop the operator's occlusion choice.
    assert "fidelity.levels.low.occlusion.enabled=false" in attempts[1]

    attempts.clear()
    monkeypatch.setattr(
        cli, "_replan_payload",
        lambda args, level: attempts.append(list(args.overrides)) or {},
    )
    cli._studio_replan(_args(), {"fidelity": "mid", "occlusion": True})
    assert "fidelity.levels.mid.occlusion.enabled=true" in attempts[0]
