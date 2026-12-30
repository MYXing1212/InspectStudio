"""T88: CAD feature extraction and manual feature selection for FMQ planning."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sim import cad_features as cf
from sim import feature_viewpoint as fv
from sim import planning_methods as pm
from sim import studio_gui, studio_state

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def door_step_features():
    return cf.extract_features(str(DATA / "car_door_inner_panel.step"))


@pytest.fixture(scope="module")
def door_stl_features():
    return cf.extract_features(str(DATA / "car_door_inner_panel.stl"))


@pytest.fixture(scope="module")
def gantry_step_features():
    return cf.extract_features(str(DATA / "gantry_plate.step"))


@pytest.fixture(scope="module")
def gantry_stl_features():
    return cf.extract_features(str(DATA / "gantry_plate.stl"))


# ---------------------------------------------------------------------------
# Extraction: STEP / IGES exact B-rep
# ---------------------------------------------------------------------------
def test_step_door_panel_yields_all_features_with_stable_ids(door_step_features):
    features = door_step_features
    assert len(features) == 28
    assert [item["id"] for item in features] == [f"F{i:03d}" for i in range(1, 29)]
    counts = cf.feature_kind_counts(features)
    assert counts["hole"] == 19
    assert counts["slot"] == 3
    assert counts["rect"] == 2
    assert counts["aperture"] == 4
    assert counts["contour"] == 0
    areas = [item["area"] for item in features]
    assert areas == sorted(areas, reverse=True)
    for item in features:
        assert item["closed"] is True
        assert 3 <= len(item["points"]) <= cf.DEFAULT_MAX_FEATURE_POINTS
        assert item["point_count"] == len(item["points"])
        assert item["kind"] in cf.FEATURE_KINDS
        assert item["kind_label"] == cf.FEATURE_KIND_LABELS[item["kind"]]
        normal = np.asarray(item["normal"], dtype=float)
        assert abs(float(np.linalg.norm(normal)) - 1.0) < 1e-5
        points = np.asarray(item["points"], dtype=float)
        assert np.all(np.isfinite(points))
        center = np.asarray(item["center"], dtype=float)
        assert np.all(np.isfinite(center))
        # The contour stays close to its own centroid: no runaway loop.
        radius = np.linalg.norm(points - center, axis=1)
        assert float(radius.max()) < 2.0 * max(item["size_mm"]) + 5.0


def test_step_extraction_is_deterministic_and_format_independent(door_step_features):
    again = cf.extract_features(str(DATA / "car_door_inner_panel.step"))
    assert again == door_step_features
    iges = cf.extract_features(str(DATA / "car_door_inner_panel.igs"))
    assert len(iges) == len(door_step_features)
    assert cf.feature_kind_counts(iges) == cf.feature_kind_counts(door_step_features)
    for left, right in zip(door_step_features, iges):
        assert abs(left["area"] - right["area"]) / max(left["area"], 1.0) < 0.02


def test_gantry_plate_features_step_and_stl_agree(
    gantry_step_features, gantry_stl_features
):
    assert len(gantry_step_features) == 23
    assert len(gantry_stl_features) == 23
    assert cf.feature_kind_counts(gantry_step_features) == {
        "hole": 15,
        "slot": 8,
        "rect": 0,
        "aperture": 0,
        "contour": 0,
    }
    assert cf.feature_kind_counts(gantry_stl_features)["hole"] == 15
    step_areas = sorted(item["area"] for item in gantry_step_features)
    stl_areas = sorted(item["area"] for item in gantry_stl_features)
    for left, right in zip(step_areas, stl_areas):
        assert abs(left - right) / max(left, 1.0) < 0.02


def test_flange_housing_face_loops_become_holes():
    for name in ("flange_housing.step", "flange_housing.stl", "flange_housing.obj"):
        features = cf.extract_features(str(DATA / name))
        assert len(features) == 11, name
        assert cf.feature_kind_counts(features)["hole"] == 11, name
        for item in features:
            assert item["kind"] == "hole"
            assert item["diameter_mm"] > 0.0


def test_mesh_features_match_step_on_other_plates():
    pairs = [
        ("structural_bracket.step", "structural_bracket.stl", 14),
        ("t8_housing_bracket.step", "t8_housing_bracket.stl", 9),
    ]
    for step_name, stl_name, expected in pairs:
        step_features = cf.extract_features(str(DATA / step_name))
        stl_features = cf.extract_features(str(DATA / stl_name))
        assert len(step_features) == expected, step_name
        assert len(stl_features) == expected, stl_name
        assert cf.feature_kind_counts(step_features) == cf.feature_kind_counts(
            stl_features
        )


# ---------------------------------------------------------------------------
# Translation, filters, empty and invalid input
# ---------------------------------------------------------------------------
def test_translation_shifts_centres_and_contours_but_not_normals(gantry_step_features):
    offset = (120.5, -40.0, 17.25)
    shifted = cf.extract_features(
        str(DATA / "gantry_plate.step"), translation=offset
    )
    assert len(shifted) == len(gantry_step_features)
    for base, moved in zip(gantry_step_features, shifted):
        assert moved["id"] == base["id"]
        assert moved["normal"] == base["normal"]
        assert np.allclose(
            np.asarray(moved["center"]) - np.asarray(base["center"]), offset, atol=1e-3
        )
        assert np.allclose(
            np.asarray(moved["points"]) - np.asarray(base["points"]), offset, atol=1e-3
        )


def test_max_points_and_max_features_caps_are_honoured():
    capped = cf.extract_features(
        str(DATA / "car_door_inner_panel.step"), max_points=16, max_features=5
    )
    assert len(capped) == 5
    assert [item["id"] for item in capped] == [f"F{i:03d}" for i in range(1, 6)]
    for item in capped:
        assert 3 <= len(item["points"]) <= 16


def test_feature_kind_counts_always_lists_every_kind():
    counts = cf.feature_kind_counts([])
    assert counts == {kind: 0 for kind in cf.FEATURE_KINDS}
    counts = cf.feature_kind_counts([{"kind": "hole"}, {"kind": "hole"}, {"kind": "weird"}])
    assert counts["hole"] == 2
    assert counts["weird"] == 1


def test_invalid_inputs_raise_clear_errors(tmp_path):
    with pytest.raises(cf.CadFeatureError):
        cf.extract_features(str(tmp_path / "missing.step"))
    bad = tmp_path / "model.xyz"
    bad.write_text("not a cad file", encoding="utf-8")
    with pytest.raises(cf.CadFeatureError):
        cf.extract_features(str(bad))
    with pytest.raises(cf.CadFeatureError):
        cf.extract_features(str(DATA / "gantry_plate.step"), max_points=2)
    with pytest.raises(cf.CadFeatureError):
        cf.extract_features(str(DATA / "gantry_plate.step"), max_features=0)
    with pytest.raises(cf.CadFeatureError):
        cf.extract_features(str(DATA / "gantry_plate.step"), min_area_mm2=-1.0)
    with pytest.raises(cf.CadFeatureError):
        cf.extract_features(
            str(DATA / "gantry_plate.step"), translation=(0.0, float("nan"), 0.0)
        )


def test_simple_box_mesh_has_no_interior_features(tmp_path):
    # A plain cube has only outer boundaries: nothing to plan per feature.
    path = tmp_path / "cube.stl"
    path.write_text(
        "\n".join(
            [
                "solid cube",
                "facet normal 0 0 1",
                "outer loop",
                "vertex 0 0 10",
                "vertex 10 0 10",
                "vertex 10 10 10",
                "endloop",
                "endfacet",
                "facet normal 0 0 1",
                "outer loop",
                "vertex 0 0 10",
                "vertex 10 10 10",
                "vertex 0 10 10",
                "endloop",
                "endfacet",
                "endsolid cube",
            ]
        ),
        encoding="utf-8",
    )
    assert cf.extract_features(str(path)) == []


# ---------------------------------------------------------------------------
# FeatureRegion conversion
# ---------------------------------------------------------------------------
def _sample_feature():
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    points = np.stack([10.0 * np.cos(angles), 10.0 * np.sin(angles), np.zeros(24)], axis=1)
    return {
        "id": "F777",
        "kind": "hole",
        "center": [0.0, 0.0, 0.0],
        "normal": [0.0, 0.0, 1.0],
        "points": points.tolist(),
        "closed": True,
    }


def test_feature_regions_apply_rigid_transform():
    angle = math.radians(90.0)
    transform = np.eye(4)
    transform[:3, :3] = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0],
         [math.sin(angle), math.cos(angle), 0.0],
         [0.0, 0.0, 1.0]]
    )
    transform[:3, 3] = [5.0, -3.0, 2.0]
    regions = cf.feature_regions([_sample_feature()], transform=transform)
    assert len(regions) == 1
    region = regions[0]
    assert isinstance(region, fv.FeatureRegion)
    assert region.feature_id == "F777"
    assert region.kind == "hole"
    assert region.closed is True
    assert region.depth_threshold_mm == 0.0
    # (10, 0, 0) -> rotated 90 deg about Z -> (0, 10, 0) -> shifted.
    first = region.points[0]
    assert np.allclose(first, [5.0, 7.0, 2.0], atol=1e-9)
    assert np.allclose(region.normals, [0.0, 0.0, 1.0], atol=1e-9)
    assert len(region) == 24


def test_feature_regions_skip_empty_and_reject_bad_transform():
    regions = cf.feature_regions(
        [
            {"id": "empty", "points": [], "normal": [0, 0, 1]},
        ]
    )
    assert regions == []
    with pytest.raises(cf.CadFeatureError):
        cf.feature_regions(
            [{"id": "no-normal", "points": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}]
        )
    with pytest.raises(cf.CadFeatureError):
        cf.feature_regions([_sample_feature()], transform=np.eye(2))
    with pytest.raises(cf.CadFeatureError):
        cf.feature_regions([_sample_feature()], depth_threshold_mm=-1.0)


def test_feature_regions_can_downsample_contours():
    regions = cf.feature_regions([_sample_feature()], max_points=12)
    assert len(regions) == 1
    assert 3 <= len(regions[0].points) <= 12
    assert len(regions[0].normals) == len(regions[0].points)


# ---------------------------------------------------------------------------
# GUI: parsing, list, selection and planning with ticked features
# ---------------------------------------------------------------------------
class _RecordingDpg:
    def __init__(self) -> None:
        self.values: dict = {}
        self.checkboxes: list = []
        self.selectables: list = []
        self.groups: list = []
        self.configured: dict = {}
        self.themes: dict = {}
        self.deleted: list = []

    def set_value(self, tag, value):
        self.values[tag] = value

    def delete_item(self, tag, **kwargs):
        self.deleted.append(tag)
        if kwargs.get("children_only"):
            self.checkboxes = []
            self.selectables = []

    def add_checkbox(self, **kwargs):
        self.checkboxes.append(kwargs)
        return kwargs.get("tag")

    def add_selectable(self, **kwargs):
        self.selectables.append(kwargs)
        return kwargs.get("tag")

    def add_group(self, **kwargs):
        self.groups.append(kwargs)
        return kwargs.get("tag")

    def add_text(self, *args, **kwargs):
        return kwargs.get("tag")

    def does_item_exist(self, tag):
        return True

    def configure_item(self, tag, **kwargs):
        self.configured.setdefault(tag, {}).update(kwargs)

    def bind_item_theme(self, tag, theme):
        self.themes[tag] = theme


def _feature_workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.dpg = _RecordingDpg()
    ws._status_hint = ""
    ws._apply = lambda action: studio_state.apply_action(ws.state, action)
    ws._refresh_labels = lambda: None
    return ws


def test_load_cad_features_populates_list_and_selects_all():
    ws = _feature_workspace()
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    assert len(ws._cad_features) == 23
    assert len(ws._selected_feature_ids) == 23
    assert len(ws.dpg.checkboxes) == 23
    first = ws.dpg.checkboxes[0]
    assert first["tag"] == "feat_chk_F001"
    assert first["default_value"] is True
    assert first["parent"] == "feat_row_group_F001"
    first_row = ws.dpg.selectables[0]
    assert first_row["tag"] == "feat_row_F001"
    assert "腰形槽" in first_row["label"] and "mm²" in first_row["label"]
    assert "F001" in first_row["label"]
    assert ws.dpg.themes["feat_row_F001"] == "studio_theme_feature_active"
    assert ws.dpg.themes["feat_row_F002"] == "studio_theme_feature_row"
    summary = ws.dpg.values["features_summary"]
    assert "共 23 个" in summary
    assert "已选 23" in summary
    assert "圆孔15" in summary
    assert "腰形槽8" in summary
    # Loading must not silently switch the planning method.
    assert ws.state.planning_method == "normal_raster"


def test_toggling_a_feature_updates_selection_and_switches_method():
    ws = _feature_workspace()
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    ws._on_feature_toggle(None, False, "F001")
    assert "F001" not in ws._selected_feature_ids
    assert len(ws._selected_feature_ids) == 22
    assert ws.state.planning_method == "normal_raster"
    ws._on_feature_toggle(None, True, "F001")
    assert "F001" in ws._selected_feature_ids
    assert ws.state.planning_method == "feature_fmq"
    assert "已选 23" in ws.dpg.values["features_summary"]
    # A tick alone pins the feature-oriented method without another click.
    ws._on_features_none()
    assert ws._selected_feature_ids == set()
    assert ws.state.planning_method == "feature_fmq"
    assert "已选 0" in ws.dpg.values["features_summary"]
    ws._on_features_all()
    assert len(ws._selected_feature_ids) == 23
    assert "已选 23" in ws.dpg.values["features_summary"]


def test_load_cad_features_survives_parse_failure(tmp_path):
    ws = _feature_workspace()
    bad = tmp_path / "broken.step"
    bad.write_text("not a step file", encoding="utf-8")
    ws._load_cad_features(str(bad))
    assert ws._cad_features == []
    assert ws._selected_feature_ids == set()
    assert ws._feature_parse_error != ""
    assert "解析失败" in ws.dpg.values["features_summary"]
    ws._load_cad_features("")
    assert ws._feature_parse_error == ""
    assert ws.dpg.values["features_summary"] == "特征：等待工件导入"


def _plane_workpiece(size: float = 240.0):
    xs = np.linspace(-size / 2, size / 2, 9)
    vertices = np.array([[x, y, 0.0] for y in xs for x in xs])
    triangles = []
    for row in range(8):
        for col in range(8):
            i = row * 9 + col
            triangles.append([i, i + 1, i + 9])
            triangles.append([i + 1, i + 10, i + 9])
    return {"vertices": vertices.tolist(), "triangles": triangles}


def _circle_feature(center_xy=(0.0, 0.0), radius=20.0, feature_id="F001"):
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    points = np.stack(
        [
            center_xy[0] + radius * np.cos(angles),
            center_xy[1] + radius * np.sin(angles),
            np.zeros(24),
        ],
        axis=1,
    )
    return {
        "id": feature_id,
        "kind": "hole",
        "kind_label": "圆孔",
        "center": [center_xy[0], center_xy[1], 0.0],
        "normal": [0.0, 0.0, 1.0],
        "area": math.pi * radius * radius,
        "size_mm": [2.0 * radius, 2.0 * radius],
        "points": points.tolist(),
        "point_count": 24,
    }


def test_feature_fmq_plan_uses_only_ticked_features(monkeypatch):
    ws = _feature_workspace()
    ws.state.planning_method = "feature_fmq"
    ws._preview_workpiece = lambda: _plane_workpiece()
    ws._planning_cone = lambda: pm.ScanCone(
        fov_width_deg=45.0,
        fov_height_deg=30.0,
        working_distance_mm=500.0,
        dof_min_mm=350.0,
        dof_max_mm=650.0,
    )
    ws._workpiece_transform = lambda: np.array(
        [[1.0, 0.0, 0.0, 100.0],
         [0.0, 1.0, 0.0, -50.0],
         [0.0, 0.0, 1.0, 25.0],
         [0.0, 0.0, 0.0, 1.0]]
    )
    ws._cad_features = [
        _circle_feature(feature_id="F001"),
        _circle_feature(center_xy=(50.0, 0.0), radius=10.0, feature_id="F002"),
    ]
    ws._selected_feature_ids = {"F002"}
    captured = []
    original_plan = pm.plan

    def spy(scene, method, **options):
        captured.append((scene, method, options))
        return original_plan(scene, method, **options)

    monkeypatch.setattr(pm, "plan", spy)
    ws._on_view_plan_clicked()
    assert len(captured) == 1
    scene, method, _options = captured[0]
    assert method == "feature_fmq"
    assert len(scene.features) == 1
    region = scene.features[0]
    assert region.feature_id == "F002"
    # The feature contour is moved with the workpiece pose before planning.
    centers = region.points.mean(axis=0)
    assert np.allclose(centers[:2], [150.0, -50.0], atol=2.0)
    assert math.isclose(float(centers[2]), 25.0, abs_tol=1e-6)
    assert ws.view_plan["method"] == "feature_fmq"
    summary = ws.dpg.values["view_plan_summary"]
    assert "已选特征 1" in summary
    # The FMQ verdict is fed back into the feature browser rows and detail.
    assert "F002" in ws._feature_plan_reports
    labels = [row["label"] for row in ws.dpg.selectables]
    assert any(label.startswith("F002 ") and ("✓" in label or "✗" in label) for label in labels)
    assert "上次规划" in ws.dpg.values["feature_detail"]


def test_unselected_feature_fmq_falls_back_to_auto_and_says_so(monkeypatch):
    ws = _feature_workspace()
    ws.state.planning_method = "feature_fmq"
    ws._preview_workpiece = lambda: _plane_workpiece()
    ws._planning_cone = lambda: pm.ScanCone()
    ws._workpiece_transform = lambda: np.eye(4)
    ws._cad_features = [_circle_feature(feature_id="F001")]
    ws._selected_feature_ids = set()
    captured = []
    original_plan = pm.plan

    def spy(scene, method, **options):
        captured.append((scene, method))
        return original_plan(scene, method, **options)

    monkeypatch.setattr(pm, "plan", spy)
    ws._on_view_plan_clicked()
    assert captured and captured[0][0].features == ()
    assert "未选特征：自动提取" in ws.dpg.values["view_plan_summary"]


def test_non_feature_method_ignores_ticked_features(monkeypatch):
    ws = _feature_workspace()
    ws.state.planning_method = "normal_raster"
    ws._preview_workpiece = lambda: _plane_workpiece()
    ws._planning_cone = lambda: pm.ScanCone()
    ws._workpiece_transform = lambda: np.eye(4)
    ws._cad_features = [_circle_feature(feature_id="F001")]
    ws._selected_feature_ids = {"F001"}
    captured = []
    original_plan = pm.plan

    def spy(scene, method, **options):
        captured.append((scene, method))
        return original_plan(scene, method, **options)

    monkeypatch.setattr(pm, "plan", spy)
    ws._on_view_plan_clicked()
    assert captured[0][1] == "normal_raster"
    assert captured[0][0].features == ()
    assert "已选特征" not in ws.dpg.values["view_plan_summary"]


def test_feature_view_plan_text_lists_feasible_feature_count():
    result = pm.PlanResult(
        method="feature_fmq",
        viewpoints=[],
        coverage_fraction=0.5,
        path_length_mm=10.0,
        audit={},
        stats={"feature_total": 3, "feature_feasible": 2},
    )
    text = studio_gui._StudioWorkspace._view_plan_text(result)
    assert "特征可测 2/3" in text


# ---------------------------------------------------------------------------
# Industrial feature browser UX: filter / search / sort / detail / overlay
# ---------------------------------------------------------------------------
def test_feature_ui_section_exposes_browser_widgets():
    from test_t17_studio_layout import _workspace
    from test_t59_ui_redesign import _TagDpg

    ws = _workspace()
    ws.dpg = _TagDpg()
    ws._build_planning_tab()
    for tag in (
        "btn_features_all",
        "btn_features_none",
        "btn_features_invert",
        "combo_feature_filter",
        "input_feature_search",
        "chk_feature_overlay",
        "features_summary",
        "features_list",
        "feature_detail",
        "btn_feature_only",
        "btn_feature_focus",
        "btn_feature_sort",
        "btn_extract_features",
    ):
        assert tag in ws.dpg.kwargs, tag
    assert ws.dpg.kwargs["features_list"]["height"] >= 160


def test_feature_browser_filters_searches_and_reports_visible_count():
    ws = _feature_workspace()
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    ws._on_feature_filter_changed(None, "圆孔 (15)")
    assert len(ws.dpg.selectables) == 15
    assert all("圆孔" in row["label"] for row in ws.dpg.selectables)
    summary = ws.dpg.values["features_summary"]
    assert "已选 23" in summary and "显示 15" in summary
    # Filtering is a view: hidden selected rows stay selected.
    ws._on_feature_filter_changed(None, "全部 (23)")
    assert len(ws.dpg.selectables) == 23
    ws._on_feature_search_changed(None, "F003")
    assert [row["tag"] for row in ws.dpg.selectables] == ["feat_row_F003"]
    assert "显示 1" in ws.dpg.values["features_summary"]
    ws._on_feature_search_changed(None, "腰形槽")
    assert len(ws.dpg.selectables) == 8
    assert all("腰形槽" in row["label"] for row in ws.dpg.selectables)
    # A filter with zero matches shows an explanatory row instead of crashing.
    ws._on_feature_search_changed(None, "zzz-no-such-feature")
    assert ws.dpg.selectables == []
    ws._on_feature_filter_changed(None, "全部 (23)")
    ws._on_feature_search_changed(None, "")
    assert len(ws.dpg.selectables) == 23


def test_feature_browser_cycles_sort_modes():
    ws = _feature_workspace()
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    assert ws.dpg.configured["btn_feature_sort"]["label"] == "⇅ 面积↓"
    ws._on_feature_sort_clicked()
    assert ws.dpg.configured["btn_feature_sort"]["label"] == "⇅ 编号↑"
    assert [row["tag"] for row in ws.dpg.selectables] == [
        f"feat_row_F{i:03d}" for i in range(1, 24)
    ]
    ws._on_feature_sort_clicked()
    assert ws.dpg.configured["btn_feature_sort"]["label"] == "⇅ 类型"
    labels = [row["label"] for row in ws.dpg.selectables]
    assert all("圆孔" in label for label in labels[:15])
    assert all("腰形槽" in label for label in labels[15:])
    ws._on_feature_sort_clicked()
    assert ws.dpg.configured["btn_feature_sort"]["label"] == "⇅ 面积↓"


def test_active_feature_row_shows_detail_and_focuses_camera():
    ws = _feature_workspace()
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    # The first feature is active after load, so its detail card is populated.
    assert "F001" in ws.dpg.values["feature_detail"]
    assert ws.dpg.themes["feat_row_F001"] == "studio_theme_feature_active"
    # Selectable only paints its Header fill while its value is true, so the
    # active row must also carry the selected state (not just a theme).
    row_defaults = {row["tag"]: row.get("default_value") for row in ws.dpg.selectables}
    assert row_defaults["feat_row_F001"] is True
    assert row_defaults["feat_row_F003"] is False
    assert ws.dpg.values["feat_row_F001"] is True
    ws._on_feature_row_clicked(None, None, "F003")
    assert ws._feature_active_id == "F003"
    assert ws.dpg.themes["feat_row_F003"] == "studio_theme_feature_active"
    assert ws.dpg.themes["feat_row_F001"] == "studio_theme_feature_row"
    assert ws.dpg.values["feat_row_F003"] is True
    assert ws.dpg.values["feat_row_F001"] is False
    detail = ws.dpg.values["feature_detail"]
    assert "F003" in detail and "圆孔" in detail and "中心" in detail
    assert "尚未规划" in detail
    assert ws.dpg.configured["btn_feature_focus"]["enabled"] is True
    # Focus applies the current workpiece placement and zooms to feature size.
    offset = np.array(
        [[1.0, 0.0, 0.0, 10.0],
         [0.0, 1.0, 0.0, -5.0],
         [0.0, 0.0, 1.0, 2.0],
         [0.0, 0.0, 0.0, 1.0]]
    )
    ws._workpiece_transform = lambda: offset
    ws._center = np.zeros(3)
    ws._center_home = np.zeros(3)
    ws._distance = 999.0
    ws._scene_dirty = False
    ws._refresh_labels = lambda: None
    ws._on_feature_focus_clicked()
    feature = next(f for f in ws._cad_features if f["id"] == "F003")
    expected = np.asarray(feature["center"], float) + np.array([10.0, -5.0, 2.0])
    assert np.allclose(ws._center, expected, atol=1e-6)
    assert np.allclose(ws._center_home, expected, atol=1e-6)
    assert 180.0 <= ws._distance <= 2000.0
    assert ws._scene_dirty is True
    assert "聚焦特征 F003" in ws._status_hint


def test_feature_actions_only_active_and_invert_selection():
    ws = _feature_workspace()
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    ws._on_feature_row_clicked(None, None, "F005")
    ws._on_feature_only_clicked()
    assert ws._selected_feature_ids == {"F005"}
    assert ws.state.planning_method == "feature_fmq"
    assert "已选 1" in ws.dpg.values["features_summary"]
    assert ws.dpg.values["feat_chk_F005"] is True
    assert ws.dpg.values["feat_chk_F001"] is False
    ws._on_features_invert()
    assert len(ws._selected_feature_ids) == 22
    assert "F005" not in ws._selected_feature_ids
    assert ws.dpg.values["feat_chk_F005"] is False
    assert ws.dpg.values["feat_chk_F001"] is True


def test_plan_reports_drive_row_verdicts_and_detail():
    ws = _feature_workspace()
    ws._cad_features = [_circle_feature(feature_id="F001")]
    ws._selected_feature_ids = {"F001"}
    ws._feature_active_id = "F001"
    ws._feature_plan_reports = {
        "F001": {
            "id": "F001",
            "feasible": False,
            "completeness": 0.5,
            "uniformity": 0.42,
        }
    }
    label = ws._feature_row_label(ws._cad_features[0])
    assert "✗" in label and "F001" in label
    detail = ws._feature_detail_text()
    assert "✗ 不可测" in detail and "完整度 50%" in detail and "均匀性 0.42" in detail
    tooltip = ws._feature_tooltip(ws._cad_features[0])
    assert "不可测" in tooltip
    ws._feature_plan_reports = {
        "F001": {
            "id": "F001",
            "feasible": True,
            "completeness": 1.0,
            "uniformity": 0.0,
        }
    }
    assert "✓" in ws._feature_row_label(ws._cad_features[0])
    assert "✓ 可测" in ws._feature_detail_text()
    summary = ws._feature_summary_text()
    assert "可测 1/1" in summary


def test_feature_overlay_highlights_selected_and_active_contours():
    o3d = pytest.importorskip("open3d")
    ws = _feature_workspace()
    ws.o3d = o3d
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    added = []
    removed = []

    class _Scene:
        def remove_geometry(self, name):
            removed.append(name)

    ws.scene = _Scene()
    ws._add_material = lambda name, geometry, shader, **kwargs: added.append(
        (name, geometry, shader, kwargs)
    )
    ws._workpiece_prop_names = []
    ws._object_transforms_applied = {"workpiece": np.eye(4)}
    ws._feature_active_id = "F003"
    ws._sync_feature_overlay()
    assert ws._feature_guide_names == ["__feature_guides__"]
    assert "__feature_guides__" in ws._workpiece_prop_names
    assert len(added) == 1
    name, lineset, shader, options = added[0]
    assert name == "__feature_guides__" and shader == "unlitLine"
    assert options["line_width"] >= 3.0
    total_points = sum(f["point_count"] for f in ws._cad_features)
    assert len(lineset.points) == total_points
    assert len(lineset.lines) == total_points
    colors = np.asarray(lineset.colors)
    active = next(f for f in ws._cad_features if f["id"] == "F003")
    assert np.any(np.all(np.isclose(colors, [1.0, 0.62, 0.28]), axis=1))
    assert np.any(np.all(np.isclose(colors, [0.30, 0.78, 1.0]), axis=1))
    assert len(colors) == total_points
    assert active["point_count"] > 0
    # A second sync replaces the previous guide instead of stacking copies.
    ws._sync_feature_overlay()
    assert removed == ["__feature_guides__"]
    assert ws._workpiece_prop_names.count("__feature_guides__") == 1
    assert "workpiece" not in ws._object_transforms_applied
    # Clearing every selection removes the overlay geometry.
    ws._feature_active_id = ""
    ws._selected_feature_ids = set()
    ws._sync_feature_overlay()
    assert ws._feature_guide_names == []
    assert "__feature_guides__" not in ws._workpiece_prop_names


def test_feature_overlay_toggle_hides_and_restores_guides():
    o3d = pytest.importorskip("open3d")
    ws = _feature_workspace()
    ws.o3d = o3d
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    added = []

    class _Scene:
        def remove_geometry(self, name):
            return None

    ws.scene = _Scene()
    ws._add_material = lambda name, geometry, shader, **kwargs: added.append(name)
    ws._workpiece_prop_names = []
    ws._on_feature_overlay_toggled(None, False)
    assert ws._feature_guide_names == []
    assert "__feature_guides__" not in ws._workpiece_prop_names
    assert "关" in ws._status_hint
    assert added == []
    ws._on_feature_overlay_toggled(None, True)
    assert ws._feature_guide_names == ["__feature_guides__"]
    assert "__feature_guides__" in ws._workpiece_prop_names
    assert added == ["__feature_guides__"]
    assert "开" in ws._status_hint


def test_overlay_hidden_when_workpiece_layer_is_off():
    o3d = pytest.importorskip("open3d")
    ws = _feature_workspace()
    ws.o3d = o3d
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    ws.state.layers["workpiece"] = False
    assert ws._feature_guide_geometries() == []
    ws.state.layers["workpiece"] = True
    guides = ws._feature_guide_geometries()
    assert len(guides) == 1 and guides[0][0] == "__feature_guides__"


def test_feature_overlay_toggle_hides_and_restores_guides():
    o3d = pytest.importorskip("open3d")
    ws = _feature_workspace()
    ws.o3d = o3d
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    added = []

    class _Scene:
        def remove_geometry(self, name):
            return None

    ws.scene = _Scene()
    ws._add_material = lambda name, geometry, shader, **kwargs: added.append(name)
    ws._workpiece_prop_names = []
    ws._on_feature_overlay_toggled(None, False)
    assert ws._feature_guide_names == []
    assert "__feature_guides__" not in ws._workpiece_prop_names
    assert "关" in ws._status_hint
    assert added == []
    ws._on_feature_overlay_toggled(None, True)
    assert ws._feature_guide_names == ["__feature_guides__"]
    assert "__feature_guides__" in ws._workpiece_prop_names
    assert added == ["__feature_guides__"]
    assert "开" in ws._status_hint


def test_overlay_hidden_when_workpiece_layer_is_off():
    o3d = pytest.importorskip("open3d")
    ws = _feature_workspace()
    ws.o3d = o3d
    ws._load_cad_features(str(DATA / "gantry_plate.step"))
    ws.state.layers["workpiece"] = False
    assert ws._feature_guide_geometries() == []
    ws.state.layers["workpiece"] = True
    guides = ws._feature_guide_geometries()
    assert len(guides) == 1 and guides[0][0] == "__feature_guides__"


def test_load_part_parses_features_without_changing_import_status():
    import pytest as _pytest
    from test_t11_gui_audit_fixes import _gui_workspace

    o3d = _pytest.importorskip("open3d")
    ws = _gui_workspace()
    ws.o3d = o3d
    ws._queue_previews = lambda: None
    ws._sync_tree_checks = lambda: None
    ws._center = [250.0, -150.0, 350.0]
    ws._distance = 1650.0
    part = DATA / "t8_housing_bracket.step"
    ws._load_part(str(part))
    assert len(ws._cad_features) == 9
    assert len(ws._selected_feature_ids) == 9
    assert ws._feature_parse_error == ""
    assert ws._status_hint == f"已导入 {part.name}"
    assert "共 9 个" in ws.dpg.values["features_summary"]
    assert "已选 9" in ws.dpg.values["features_summary"]
    assert "F001" in ws.dpg.values["feature_detail"]
    assert ws._feature_active_id == "F001"
