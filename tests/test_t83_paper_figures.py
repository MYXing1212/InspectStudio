# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T83 -- paper-style figure rendering, canvas themes and the 配图 ribbon page.

Covers the pure appearance presets (``sim.figure_style``), every Pillow
renderer in ``sim.paper_figures`` (scene, feature sheet, method comparison,
observability, four method schematics, CLI), the state/ribbon wiring and the
live 3D scene background / ground-grid switch.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from sim import figure_style, paper_figures, planning_methods, studio_state
from sim import studio_gui, studio_ribbon_qt, studio_ui


# ---------------------------------------------------------------------------
# Fixtures: a flat plate and a folded plate (two 30-degree flanks)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _plane_mesh():
    size, steps = 400.0, 11
    xs = np.linspace(-size / 2, size / 2, steps)
    ys = np.linspace(-size / 2, size / 2, steps)
    vertices = np.array([[x, y, 0.0] for y in ys for x in xs])
    triangles = []
    for row in range(steps - 1):
        for col in range(steps - 1):
            i = row * steps + col
            triangles.append([i, i + 1, i + steps])
            triangles.append([i + 1, i + steps + 1, i + steps])
    return {
        "vertices": vertices.tolist(),
        "triangles": np.asarray(triangles, dtype=int).tolist(),
    }


@lru_cache(maxsize=1)
def _folded_mesh():
    slope = math.tan(math.radians(30.0))
    xs = np.linspace(0.0, 200.0, 7)
    ys = np.linspace(-100.0, 100.0, 7)
    halves = []
    for sign in (-1.0, 1.0):
        grid = np.array([[sign * x, y, slope * x] for y in ys for x in xs])
        triangles = []
        for row in range(6):
            for col in range(6):
                i = row * 7 + col
                if sign > 0:
                    triangles.append([i, i + 1, i + 7])
                    triangles.append([i + 1, i + 8, i + 7])
                else:
                    triangles.append([i, i + 7, i + 1])
                    triangles.append([i + 1, i + 7, i + 8])
        halves.append((grid, np.asarray(triangles, dtype=int)))
    vertices = np.vstack([halves[0][0], halves[1][0]])
    triangles = np.vstack([halves[0][1], halves[1][1] + len(halves[0][0])])
    return {"vertices": vertices.tolist(), "triangles": triangles.tolist()}


def _bytes(image: Image.Image) -> bytes:
    return image.convert("RGB").tobytes()


# ---------------------------------------------------------------------------
# Appearance presets
# ---------------------------------------------------------------------------
def test_scene_theme_presets_are_complete_and_distinct():
    assert figure_style.DEFAULT_SCENE_THEME == "dark"
    assert figure_style.SCENE_THEME_NAMES == ("dark", "light", "white")
    required = {
        "label", "is_light", "background_rgba", "background_rgb", "grid_rgb",
        "grid_axis_rgb", "panel_rgb", "panel_alt_rgb", "border_rgb", "text_rgb",
        "muted_rgb", "mesh_rgb", "mesh_ghost_rgb", "accent_rgb", "ok_rgb",
        "warn_rgb", "error_rgb", "series",
    }
    backgrounds = set()
    for name in figure_style.SCENE_THEME_NAMES:
        theme = figure_style.SCENE_THEMES[name]
        assert required <= set(theme)
        assert len(theme["series"]) >= 6
        rgba = figure_style.scene_background_rgba(name)
        assert len(rgba) == 4 and rgba[3] == 1.0
        assert all(0.0 <= value <= 1.0 for value in rgba)
        backgrounds.add(tuple(round(v, 3) for v in rgba[:3]))
        grid_rgb, axis_rgb = figure_style.grid_colors(name)
        assert len(grid_rgb) == 3 and len(axis_rgb) == 3
    assert len(backgrounds) == 3


def test_scene_theme_lookup_falls_back_to_dark_and_copies():
    assert figure_style.normalize_scene_theme("WHITE") == "white"
    assert figure_style.normalize_scene_theme("") == "dark"
    assert figure_style.normalize_scene_theme("neon") == "dark"
    assert figure_style.scene_theme("bogus") is figure_style.SCENE_THEMES["dark"]
    palette = figure_style.figure_palette("light")
    assert palette["name"] == "light" and palette["is_light"] is True
    palette["mesh_rgb"] = (0, 0, 0)
    assert figure_style.SCENE_THEMES["light"]["mesh_rgb"] != (0, 0, 0)


# ---------------------------------------------------------------------------
# Mesh parsing / projection primitives
# ---------------------------------------------------------------------------
def test_mesh_parser_rejects_invalid_data_without_raising():
    empty_v, empty_t = paper_figures._parse_mesh(None, None)
    assert empty_v.shape == (0, 3) and empty_t.shape == (0, 3)
    verts = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]
    parsed_v, parsed_t = paper_figures._parse_mesh(verts, [[0, 1, 5], [0, 1, 2], [-1, 0, 1]])
    assert len(parsed_v) == 3
    assert parsed_t.tolist() == [[0, 1, 2]]
    flat_v, flat_t = paper_figures._parse_mesh(verts, [0, 1, 2])
    assert len(flat_v) == 3 and len(flat_t) == 1
    bad_v, bad_t = paper_figures._parse_mesh("not a mesh", [[0, 1, 2]])
    assert len(bad_v) == 0 and len(bad_t) == 0


def test_projector_projects_within_rect_and_orders_depth():
    plane = _plane_mesh()
    vertices = np.asarray(plane["vertices"], dtype=float)
    rect = (0.0, 0.0, 400.0, 300.0)
    proj = paper_figures._Projector(vertices, rect, pad=10.0)
    xy = proj.project(vertices)
    assert xy.shape == (len(vertices), 2)
    assert xy[:, 0].min() >= rect[0] + 9.0 and xy[:, 0].max() <= rect[2] - 9.0
    assert xy[:, 1].min() >= rect[1] + 9.0 and xy[:, 1].max() <= rect[3] - 9.0
    single = proj.project(vertices[0])
    assert single.shape == (2,)
    assert np.allclose(single, xy[0])
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])
    depth = proj.depth(points)
    eye = proj.eye_dir
    assert depth[1] > depth[0] if eye[2] > 0 else depth[1] < depth[0]


# ---------------------------------------------------------------------------
# Scene figure
# ---------------------------------------------------------------------------
def test_render_scene_view_follows_theme_and_grid_switch():
    white = paper_figures.render_scene_view(workpiece=_folded_mesh(), theme="white")
    assert white.size == (1400, 900)
    assert white.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
    dark = paper_figures.render_scene_view(workpiece=_folded_mesh(), theme="dark")
    assert dark.convert("RGB").getpixel((2, 2)) == figure_style.SCENE_THEMES["dark"]["background_rgb"]
    light = paper_figures.render_scene_view(workpiece=_folded_mesh(), theme="light")
    assert light.convert("RGB").getpixel((2, 2)) == figure_style.SCENE_THEMES["light"]["background_rgb"]
    plain = _bytes(white)
    gridded = _bytes(
        paper_figures.render_scene_view(workpiece=_folded_mesh(), theme="white", grid=True)
    )
    assert plain != gridded


def test_render_scene_view_accepts_payload_and_chinese_labels():
    plane = _plane_mesh()
    payload = {
        "scene_dataset": {
            "workpiece": plane,
            "obstacles": [
                {
                    "name": "fixture",
                    "vertices": [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]],
                    "triangles": [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
                }
            ],
        },
        "trajectory_payload": {
            "waypoints": [
                {
                    "sensor_pose": {"position_mm": [10.0, 20.0, 300.0]},
                    "is_measurement": True,
                },
                {
                    "sensor_pose": {"position_mm": [120.0, 20.0, 280.0]},
                    "is_measurement": True,
                },
                {"sensor_pose": {"position_mm": [180.0, 60.0, 250.0]}},
            ]
        },
    }
    base = _bytes(paper_figures.render_scene_view(payload=payload, theme="white"))
    with_path = _bytes(
        paper_figures.render_scene_view(payload=payload, theme="white", language="zh")
    )
    assert base != with_path
    assert paper_figures.render_scene_view(workpiece=_plane_mesh(), theme="white").size == (1400, 900)


def test_render_scene_view_requires_a_mesh_or_obstacles():
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_scene_view(workpiece={"vertices": [], "triangles": []})
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_scene_view(payload={})


# ---------------------------------------------------------------------------
# Feature sheet
# ---------------------------------------------------------------------------
def test_render_feature_sheet_renders_four_panels_and_grid_option():
    base = paper_figures.render_feature_sheet(_folded_mesh(), theme="white")
    assert base.size == (1680, 1180)
    assert base.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
    gridded = paper_figures.render_feature_sheet(
        _folded_mesh(), theme="white", grid=True, language="zh"
    )
    assert gridded.size == base.size
    assert _bytes(base) != _bytes(gridded)
    again = paper_figures.render_feature_sheet(_folded_mesh(), theme="white")
    assert _bytes(base) == _bytes(again)
    dark = paper_figures.render_feature_sheet(_folded_mesh(), theme="dark")
    assert dark.convert("RGB").getpixel((2, 2)) == figure_style.SCENE_THEMES["dark"]["background_rgb"]


def test_render_feature_sheet_supports_flat_plate_and_options():
    image = paper_figures.render_feature_sheet(
        _plane_mesh(),
        options={"max_features": 1, "max_candidates": 8},
        language="en",
    )
    assert image.size == (1680, 1180)
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_feature_sheet({"vertices": [], "triangles": []})


# ---------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------
def test_render_method_comparison_subsets_and_validates_methods():
    methods = ["nbv", "gain_frontier", "feature_fmq"]
    image = paper_figures.render_method_comparison(
        _folded_mesh(), methods=methods, theme="light"
    )
    assert image.size == (1560, 860)
    assert image.convert("RGB").getpixel((2, 2)) == figure_style.SCENE_THEMES["light"]["background_rgb"]
    assert _bytes(image) == _bytes(
        paper_figures.render_method_comparison(_folded_mesh(), methods=methods, theme="light")
    )
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_method_comparison(_folded_mesh(), methods=["does_not_exist"])


def test_render_method_comparison_marks_a_failing_method(monkeypatch):
    real_plan = planning_methods.plan

    def flaky(scene, method, **options):
        if method == "nbv":
            raise RuntimeError("boom")
        return real_plan(scene, method, **options)

    monkeypatch.setattr(planning_methods, "plan", flaky)
    failed = paper_figures.render_method_comparison(
        _folded_mesh(), methods=["nbv", "visibility_cone"], theme="white"
    )
    assert failed.size == (1560, 860)
    ok = paper_figures.render_method_comparison(
        _folded_mesh(), methods=["visibility_cone"], theme="white"
    )
    assert _bytes(failed) != _bytes(ok)


# ---------------------------------------------------------------------------
# Observability figure
# ---------------------------------------------------------------------------
def test_render_observability_figure_contains_spectrum_and_summary():
    image = paper_figures.render_observability_figure(_folded_mesh(), theme="white", grid=True)
    assert image.size == (1600, 920)
    assert image.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
    again = paper_figures.render_observability_figure(_folded_mesh(), theme="white", grid=True)
    assert _bytes(image) == _bytes(again)
    zh = paper_figures.render_observability_figure(
        _folded_mesh(), theme="dark", language="zh"
    )
    assert zh.convert("RGB").getpixel((2, 2)) == figure_style.SCENE_THEMES["dark"]["background_rgb"]


def test_render_observability_figure_requires_observability_stats(monkeypatch):
    monkeypatch.setattr(
        planning_methods,
        "plan",
        lambda *_args, **_kwargs: SimpleNamespace(
            stats={}, viewpoints=[], coverage_fraction=0.0, path_length_mm=0.0
        ),
    )
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_observability_figure(_folded_mesh())


# ---------------------------------------------------------------------------
# Method schematics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", paper_figures.SCHEMATIC_NAMES)
def test_render_schematic_each_method_in_both_themes_and_languages(name):
    white = paper_figures.render_schematic(name, theme="white", language="en")
    assert white.width >= 1200 and white.height >= 700
    assert white.convert("RGB").getpixel((1, 1)) == (255, 255, 255)
    dark = paper_figures.render_schematic(name, theme="dark", language="zh")
    assert dark.convert("RGB").getpixel((1, 1)) == figure_style.SCENE_THEMES["dark"]["background_rgb"]
    assert dark.size == white.size
    assert _bytes(white) == _bytes(
        paper_figures.render_schematic(name, theme="white", language="en")
    )


def test_render_schematic_rejects_unknown_names():
    assert paper_figures.SCHEMATIC_NAMES == (
        "framework", "clustering", "candidate_viewpoints", "measurability",
    )
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_schematic("flowchart")


# ---------------------------------------------------------------------------
# Figure-set API, export and CLI
# ---------------------------------------------------------------------------
def test_render_figure_set_returns_expected_stems():
    assert set(paper_figures.FIGURE_KINDS) == {
        "scene", "feature", "compare", "observability", "schematic",
    }
    scene = paper_figures.render_figure_set("scene", workpiece=_folded_mesh())
    assert list(scene) == ["scene"]
    schemes = paper_figures.render_figure_set("schematic")
    assert list(schemes) == list(paper_figures.SCHEMATIC_NAMES)
    with pytest.raises(paper_figures.FigureError):
        paper_figures.render_figure_set("poster")


def test_export_figures_writes_png_files(tmp_path):
    written = paper_figures.export_figures(
        "schematic", tmp_path / "schematics", theme="dark", language="zh"
    )
    assert len(written) == 4
    for path in written:
        assert path.is_file() and path.suffix == ".png"
        with Image.open(path) as image:
            assert image.format == "PNG"
    prefixed = paper_figures.export_figures(
        "scene", tmp_path / "scene", workpiece=_folded_mesh(), prefix="paper_"
    )
    assert [path.name for path in prefixed] == ["paper_scene.png"]


def test_export_figures_all_writes_every_stem(tmp_path, monkeypatch):
    def fake_render(kind, **_kwargs):
        return {
            f"{kind}_{index}": Image.new("RGB", (8, 8), (255, 255, 255))
            for index in range(1)
        }

    monkeypatch.setattr(paper_figures, "render_figure_set", fake_render)
    written = paper_figures.export_figures("all", tmp_path / "all")
    expected = {f"{kind}_0.png" for kind in paper_figures.FIGURE_KINDS}
    assert {path.name for path in written} == expected
    # Real renderers cover the schematic stems that "all" expands to.
    assert set(paper_figures.FIGURE_FILES["schematic"]) == set(paper_figures.SCHEMATIC_NAMES)


def test_cli_exports_schematics_and_validates_arguments(tmp_path, capsys):
    code = paper_figures.main(
        ["--figure", "schematic", "--out", str(tmp_path), "--theme", "dark", "--language", "zh"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert '"status": "ok"' in out
    assert len(list(tmp_path.glob("*.png"))) == 4
    assert paper_figures.main(["--figure", "scene", "--out", str(tmp_path)]) == 2
    assert paper_figures.main(["--figure", "bogus", "--out", str(tmp_path)]) == 2


# ---------------------------------------------------------------------------
# State + Ribbon wiring
# ---------------------------------------------------------------------------
def test_studio_state_scene_bg_and_figure_language_actions():
    state = studio_state.StudioState()
    assert state.scene_bg == "dark"
    assert state.figure_english is True
    snapshot = state.to_dict()
    assert snapshot["scene_bg"] == "dark"
    assert snapshot["figure_english"] is True
    assert studio_state.apply_action(state, {"kind": "scene_bg", "value": "white"}) == "scene_bg:white"
    assert state.scene_bg == "white"
    assert studio_state.apply_action(state, {"kind": "scene_bg", "value": "blue"}) == "ignored:scene_bg"
    assert state.scene_bg == "white"
    assert studio_state.apply_action(state, {"kind": "figure_english", "value": False}) == "figure_english:off"
    assert state.figure_english is False
    assert state.to_dict()["figure_english"] is False
    assert studio_state.apply_action(state, {"kind": "layer", "name": "grid", "value": False}) == "layer:grid:off"
    assert state.layers["grid"] is False


def test_ribbon_has_a_figure_page_with_theme_and_export_controls():
    page = studio_ui.ribbon_page("figure")
    assert page is not None and page.label == "配图"
    items = {item.tag: item for group in page.groups for item in group.items}
    expected_commands = {
        "chk_ribbon_scene_bg_dark": "scene_bg:dark",
        "chk_ribbon_scene_bg_light": "scene_bg:light",
        "chk_ribbon_scene_bg_white": "scene_bg:white",
        "chk_ribbon_scene_grid": "scene_grid",
        "btn_ribbon_figure_scene": "figure:scene",
        "btn_ribbon_figure_feature": "figure:feature",
        "btn_ribbon_figure_compare": "figure:compare",
        "btn_ribbon_figure_observability": "figure:observability",
        "btn_ribbon_figure_schematic": "figure:schematic",
        "btn_ribbon_figure_all": "figure:all",
        "btn_ribbon_figure_open_dir": "figure_dir",
        "chk_ribbon_figure_en": "figure_english",
    }
    for tag, command in expected_commands.items():
        assert tag in items, f"missing Ribbon control {tag}"
        assert items[tag].command == command
    assert items["chk_ribbon_scene_bg_white"].kind == "check"
    assert items["chk_ribbon_scene_grid"].kind == "check"
    assert items["btn_ribbon_figure_all"].kind == "button"
    assert items["btn_ribbon_figure_open_dir"].kind == "button"
    known_icons = set(studio_ribbon_qt._GLYPHS) | set(studio_ribbon_qt._VECTOR_ICONS)
    for item in items.values():
        assert item.icon in known_icons, f"{item.tag}: unknown icon {item.icon}"
        assert not any(ch in item.label for ch in "▶⏸»‖●✎⚙…")
    commands = studio_ui.ribbon_commands()
    for token in ("figure:scene", "figure:feature", "figure:compare",
                  "figure:observability", "figure:schematic", "figure:all",
                  "figure_dir"):
        assert token in commands
    assert len(commands) == len(set(commands))


def test_ribbon_check_and_command_routing_for_figures():
    ws = object.__new__(studio_gui._StudioWorkspace)
    calls = []
    ws._apply = lambda action: calls.append(action)
    ws._refresh_labels = lambda: calls.append("refresh")
    ws._on_export_figures = lambda kind: calls.append(("export", kind))
    ws._on_open_figure_dir = lambda: calls.append("open_dir")

    ws._apply_ribbon_check("scene_bg:white", True)
    ws._apply_ribbon_check("scene_bg:white", False)  # radio stays active
    ws._apply_ribbon_check("scene_grid", False)
    ws._apply_ribbon_check("figure_english", False)
    assert calls == [
        {"kind": "scene_bg", "value": "white"},
        "refresh",
        {"kind": "layer", "name": "grid", "value": False},
        {"kind": "figure_english", "value": False},
    ]
    calls.clear()
    for token, kind in (
        ("figure:scene", "scene"),
        ("figure:feature", "feature"),
        ("figure:compare", "compare"),
        ("figure:observability", "observability"),
        ("figure:schematic", "schematic"),
        ("figure:all", "all"),
    ):
        ws._run_ribbon_command(token)
        assert calls[-1] == ("export", kind)
    ws._run_ribbon_command("figure_dir")
    assert calls[-1] == "open_dir"


def test_apply_scene_bg_marks_scene_dirty_and_sync_mirrors_checks():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.view_model = None
    ws.dpg = None
    ws._scene_dirty = False
    ws._refresh_labels = lambda: None
    ws._apply({"kind": "scene_bg", "value": "light"})
    assert ws.state.scene_bg == "light"
    assert ws._scene_dirty is True

    class _Shell:
        def __init__(self):
            self.states = {}

        def set_item_states(self, states):
            self.states = states

    ws.state = studio_state.StudioState(scene_bg="white", figure_english=False)
    ws.state.layers["grid"] = False
    ws.payload = {}
    ws._replan_future = None
    ws._playing = False
    ws._joint_dock_open = True
    ws._ribbon_shell = _Shell()
    ws._sync_ribbon_state()
    states = ws._ribbon_shell.states
    assert states["chk_ribbon_scene_bg_dark"]["checked"] is False
    assert states["chk_ribbon_scene_bg_light"]["checked"] is False
    assert states["chk_ribbon_scene_bg_white"]["checked"] is True
    assert states["chk_ribbon_scene_grid"]["checked"] is False
    assert states["chk_ribbon_figure_en"]["checked"] is False


def test_scene_signature_includes_the_canvas_theme():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._urdf = None
    ws._imported_mesh = None
    ws._imported_bounds = None
    before = ws._scene_signature()
    ws.state.scene_bg = "white"
    after = ws._scene_signature()
    assert before != after
    ws.state.scene_bg = "dark"
    assert ws._scene_signature() == before


def test_live_scene_background_and_grid_follow_the_theme():
    pytest.importorskip("open3d")
    from test_t36_selection_highlight import _workspace

    ws = _workspace()
    recorded = {}

    def set_background(color):
        recorded["bg"] = list(color)

    ws.scene.set_background = set_background
    geoms = {}
    original_add = ws.scene.add_geometry

    def add_geometry(name, geometry, material):
        geoms[name] = geometry
        return original_add(name, geometry, material)

    ws.scene.add_geometry = add_geometry

    ws.state.scene_bg = "white"
    ws._populate_scene()
    assert recorded["bg"] == list(figure_style.scene_background_rgba("white"))
    assert "__grid__" in geoms
    colors = np.asarray(geoms["__grid__"].colors)
    expected = np.asarray(figure_style.SCENE_THEMES["white"]["grid_rgb"], dtype=float) / 255.0
    ratio = colors.max(axis=0) / expected
    assert np.allclose(ratio, ratio.mean(), atol=1e-6)
    assert 0.3 < ratio.mean() <= 1.0

    ws.state.scene_bg = "dark"
    ws.state.layers["grid"] = False
    ws._scene_signature_cache = None
    geoms.clear()
    ws._populate_scene()
    assert recorded["bg"] == list(figure_style.scene_background_rgba("dark"))
    assert "__grid__" not in geoms


def test_export_figures_action_writes_scene_without_polluting_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_gui, "_ROOT", str(tmp_path))
    logs = []
    labels = []
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState(scene_bg="white", figure_english=False)
    ws.payload = {}
    ws._preview_workpiece = lambda: _folded_mesh()
    ws._planning_cone = lambda: None
    ws._status_hint = ""
    ws._log_event = lambda level, message, source="": logs.append((level, message, source))
    ws._refresh_labels = lambda: labels.append(True)

    paths = ws._on_export_figures("scene")
    assert len(paths) == 1
    image_path = Path(paths[0])
    assert image_path.is_file() and image_path.name == "scene.png"
    assert tmp_path in image_path.parents
    with Image.open(image_path) as image:
        assert image.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
    assert "已导出" in ws._status_hint
    assert logs and logs[-1][0] == "INFO" and labels

    schematics = ws._on_export_figures("schematic")
    assert len(schematics) == 4
    for path in schematics:
        assert Path(path).is_file()

    ws._preview_workpiece = lambda: {}
    ws.payload = {}
    logs.clear()
    assert ws._on_export_figures("scene") == []
    assert "请先导入工件网格" in ws._status_hint
    assert logs and logs[-1][0] == "WARN"


def test_open_figure_dir_button_reveals_last_export_or_root(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_gui, "_ROOT", str(tmp_path))
    opened = []
    monkeypatch.setattr(
        studio_gui, "open_directory", lambda path: opened.append(path) or True
    )
    logs, labels = [], []
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._status_hint = ""
    ws._log_event = lambda level, message, source="": logs.append((level, message, source))
    ws._refresh_labels = lambda: labels.append(True)

    root = tmp_path / "results" / "figures"
    assert ws._on_open_figure_dir() is True
    assert opened == [str(root)] and root.is_dir()
    assert "已打开配图导出目录" in ws._status_hint
    assert logs[-1][0] == "INFO" and logs[-1][2] == "figures" and labels

    # After an export the button reveals that run's timestamped folder ...
    last = tmp_path / "results" / "figures" / "20261230-080000-scene"
    last.mkdir(parents=True)
    ws._last_figure_dir = str(last)
    assert ws._on_open_figure_dir() is True
    assert opened[-1] == str(last)

    # ... unless it was removed, then the root is opened instead.
    last.rmdir()
    assert ws._on_open_figure_dir() is True
    assert opened[-1] == str(root)

    # Launcher failure becomes a WARN hint, never an exception.
    monkeypatch.setattr(studio_gui, "open_directory", lambda path: False)
    logs.clear()
    assert ws._on_open_figure_dir() is False
    assert "无法打开配图导出目录" in ws._status_hint
    assert logs[-1][0] == "WARN"

    # An unwritable root is reported as an error without raising.
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "results").write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(studio_gui, "_ROOT", str(blocked))
    logs.clear()
    assert ws._on_open_figure_dir() is False
    assert "无法创建配图导出目录" in ws._status_hint
    assert logs[-1][0] == "ERROR"


def test_open_directory_launches_the_platform_file_manager(monkeypatch, tmp_path):
    launched = []
    monkeypatch.setattr(
        studio_gui.os,
        "startfile",
        lambda target: launched.append(("win", target)),
        raising=False,
    )
    monkeypatch.setattr(studio_gui, "sys", SimpleNamespace(platform="win32"))
    assert studio_gui.open_directory(str(tmp_path)) is True
    assert launched[-1] == ("win", str(tmp_path))

    calls = []
    monkeypatch.setattr(
        studio_gui.subprocess,
        "Popen",
        lambda argv, **kwargs: calls.append((list(argv), kwargs)),
    )
    monkeypatch.setattr(studio_gui, "sys", SimpleNamespace(platform="darwin"))
    assert studio_gui.open_directory(str(tmp_path)) is True
    assert calls[-1][0] == ["open", str(tmp_path)]

    monkeypatch.setattr(studio_gui.shutil, "which", lambda name: "/usr/bin/xdg-open")
    monkeypatch.setattr(studio_gui, "sys", SimpleNamespace(platform="linux"))
    assert studio_gui.open_directory(str(tmp_path)) is True
    assert calls[-1][0] == ["/usr/bin/xdg-open", str(tmp_path)]

    # No desktop opener -> browser URI fallback.
    monkeypatch.setattr(studio_gui.shutil, "which", lambda name: None)
    seen = []
    monkeypatch.setattr(
        studio_gui.webbrowser, "open", lambda uri: seen.append(uri) or True
    )
    assert studio_gui.open_directory(str(tmp_path)) is True
    assert seen == [tmp_path.resolve().as_uri()]

    # Empty paths and launcher exceptions degrade to False.
    assert studio_gui.open_directory("") is False

    def boom(_target):
        raise OSError("shell unavailable")

    monkeypatch.setattr(studio_gui, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(studio_gui.os, "startfile", boom, raising=False)
    assert studio_gui.open_directory(str(tmp_path)) is False
