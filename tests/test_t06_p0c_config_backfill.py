# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T06 P0-c: imaging.* backfill, provenance, and the radiometric default.

The design (06 §1.6, D-T06-3) allows computed simulation values to drive the
forward model but forbids using them to judge a formal config field. This
module pins the three observable consequences:

  1. shipped values are `simulation_assumption`, never `config`;
  2. a formally configured field wins over the assumption and is logged as
     `config`;
  3. with neither source present, the shipped default is radiometric yet the
     measurement entry point refuses to judge (fail-closed).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import inspect_core as core

from test_t05_config_resolution import _real_configs, _sparse_configs

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")

#: P0-c adds 39 imaging.* keys to each device; the area sensor also carries the
#: P0-a2 projector baseline under the same namespace.
IMAGING_KEYS_PER_DEVICE = {"sensor.area": 40, "sensor.multiline": 39}


def _pose():
    return core.pose_from_matrix(np.eye(4))


def _sources(configs):
    return core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )["value_sources"]


def test_shipped_imaging_values_are_labelled_assumptions():
    sources = _sources(_real_configs())
    for prefix in ("sensor.area", "sensor.multiline"):
        imaging = {k: v for k, v in sources.items()
                   if k.startswith(prefix + ".imaging.")}
        assert len(imaging) == IMAGING_KEYS_PER_DEVICE[prefix]
        # `pattern` already has a formal (TODO_CONFIRM) field in sensors.json;
        # it is deliberately logged as config rather than being overwritten.
        numeric = {k: v for k, v in imaging.items()
                   if not k.endswith(".imaging.pattern")}
        assert {row["source"] for row in numeric.values()} == {
            "simulation_assumption"}
        assert imaging[prefix + ".imaging.mode"]["value"] == "radiometric"


def test_formal_imaging_field_wins_and_is_logged_as_config():
    root = json.loads(SENSORS)
    root["sensors"]["area_structured_light"]["imaging"] = {
        "mode": "geometric_proxy", "camera_focal_px": 4096.0}
    text = json.dumps(root)

    sensor = core.make_area_sensor(text)
    assert sensor.imaging().mode == core.ImagingMode.GEOMETRIC_PROXY
    assert sensor.imaging().camera.intrinsics.fx_px == 4096.0
    # The un-overridden projector focal still comes from the labelled block.
    assert sensor.imaging().projector.intrinsics.fx_px == 6125.0

    configs = _real_configs()
    configs["sensors"] = text
    sources = _sources(configs)
    assert sources["sensor.area.imaging.mode"]["source"] == "config"
    assert sources["sensor.area.imaging.camera_focal_px"]["source"] == "config"
    assert (sources["sensor.area.imaging.projector_focal_px"]["source"]
            == "simulation_assumption")


def test_sparse_config_is_radiometric_by_default_but_refuses_to_judge():
    sources = _sources(_sparse_configs())
    for prefix in ("sensor.area", "sensor.multiline"):
        row = sources[prefix + ".imaging.mode"]
        assert row["source"] == "builtin_default"
        assert row["value"] == "radiometric"

    sensor = core.make_area_sensor(_sparse_configs()["sensors"])
    assert sensor.imaging().mode == core.ImagingMode.RADIOMETRIC
    # An utterly unconfigured ImagingParams (not even the documented fallback)
    # must still refuse to judge; the default mode alone is not a certificate.
    sensor.set_imaging(core.ImagingParams())
    prediction = sensor.predict_measurement(
        [0.0, 0.0, 490.0], [0.0, 0.0, -1.0], _pose(),
        core.FidelityProfile())
    assert prediction.measurable is False
    assert prediction.reason == "config_incomplete"


def test_imaging_params_default_is_radiometric():
    params = core.ImagingParams()
    assert params.mode == core.ImagingMode.RADIOMETRIC
    assert json.loads(params.serialize_json())["mode"] == "radiometric"


def test_p0c_attribution_keeps_all_three_hashes_distinct():
    from test_t04_external_axis import (BASELINE_SHA256, CURRENT_SHA256,
                                        P0B_SHA256)
    assert len({BASELINE_SHA256, P0B_SHA256, CURRENT_SHA256}) == 3
