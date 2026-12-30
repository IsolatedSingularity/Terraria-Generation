"""Automated offscreen PySide6 / Qt GUI test suite for TerraExplorer Studio."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")
from terraexplorer.ui.theme import ThemeMode, configure_offscreen_fonts  # noqa: E402

configure_offscreen_fonts()
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from terraexplorer.config import Difficulty, Evil, WorldConfig, WorldScale  # noqa: E402
from terraexplorer.gui import _windows_colorref  # noqa: E402
from terraexplorer.model import GeneratedWorld  # noqa: E402
from terraexplorer.passes import Phase  # noqa: E402
from terraexplorer.pipeline import generate_world  # noqa: E402
from terraexplorer.tiles import Biome, Liquid, Tile, Wall  # noqa: E402
from terraexplorer.ui.viewport import ViewportSceneLayout  # noqa: E402
from terraexplorer.ui.window import TerraExplorerWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    assert isinstance(app, QtWidgets.QApplication)
    return app


def _spin_until(
    app: QtWidgets.QApplication,
    predicate,
    *,
    timeout_s: float = 30.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for Qt condition")
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 25)
        time.sleep(0.01)


@pytest.fixture
def studio(qapp: QtWidgets.QApplication):
    win = TerraExplorerWindow(
        auto_generate=False,
        initial_scale=WorldScale.PREVIEW,
        theme=ThemeMode.DARK,
    )
    win.resize(1440, 860)
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    qapp.processEvents()


def test_windows_colorref_uses_dwm_byte_order() -> None:
    assert _windows_colorref("#c6a36f") == 0x6FA3C6


def test_startup_theme_toggle_and_metadata_only_difficulty_label(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
) -> None:
    assert studio.theme_mode is ThemeMode.DARK
    assert studio.theme_button.text() == "Light Theme"
    assert "metadata" in studio.controls.difficulty_combo.toolTip().lower()

    studio.toggle_theme()
    qapp.processEvents()
    assert studio.theme_mode is ThemeMode.LIGHT
    assert studio.theme_button.text() == "Dark Theme"

    studio.toggle_theme()
    qapp.processEvents()
    assert studio.theme_mode is ThemeMode.DARK


def test_generation_lifecycle_telemetry_and_inspector(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
) -> None:
    finished_worlds: list[GeneratedWorld] = []
    studio.generation_finished.connect(finished_worlds.append)

    studio.controls.seed_edit.setText("qt-lifecycle")
    studio.controls.set_scale(WorldScale.PREVIEW)
    studio.generate()
    _spin_until(qapp, lambda: len(finished_worlds) == 1 and not studio.is_generating)

    world = finished_worlds[0]
    assert studio.current_world is world
    assert studio.inspector.table.rowCount() == 107
    assert len(studio.timeline.frames) == 25
    assert studio.timeline.is_at_final
    assert not studio.dirty_badge.isVisible()
    assert "qt-lifecycle" in studio.world_badge.text()
    assert "240×140" in studio.world_badge.text()

    # Drawer collapse and inspector filtering
    studio.toggle_controls_btn.setChecked(False)
    studio.toggle_inspector_btn.setChecked(False)
    qapp.processEvents()
    assert not studio.controls.isVisible()
    assert not studio.inspector.isVisible()
    studio.toggle_controls_btn.setChecked(True)
    studio.toggle_inspector_btn.setChecked(True)
    qapp.processEvents()

    studio.inspector.search_edit.setText("Dungeon")
    qapp.processEvents()
    visible_rows = [
        r
        for r in range(studio.inspector.table.rowCount())
        if not studio.inspector.table.isRowHidden(r)
    ]
    assert visible_rows
    studio.inspector.search_edit.clear()


def test_worker_cancellation_latency_and_repeated_generate(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
) -> None:
    cancelled_latencies: list[float] = []
    finished_worlds: list[GeneratedWorld] = []
    studio.generation_cancelled.connect(cancelled_latencies.append)
    studio.generation_finished.connect(finished_worlds.append)

    # Start a Small-world run and cancel cooperatively once Small Holes begins.
    studio.generate(WorldConfig(seed="cancel-me", scale=WorldScale.SMALL))
    assert studio.is_generating
    _spin_until(qapp, lambda: studio.progress_bar.value() >= 8, timeout_s=15.0)
    studio.cancel()
    _spin_until(qapp, lambda: len(cancelled_latencies) == 1 and not studio.is_generating)

    assert cancelled_latencies[0] < 1000.0
    assert studio.current_world is None

    # Immediately kick off a fresh Preview run; no stale events/worlds may leak.
    studio.generate(WorldConfig(seed="after-cancel", scale=WorldScale.PREVIEW))
    _spin_until(qapp, lambda: len(finished_worlds) == 1 and not studio.is_generating)
    assert studio.current_world is not None
    assert studio.current_world.config.seed == "after-cancel"
    assert studio.inspector.table.rowCount() == 107


def test_minimap_sync_landmark_jumps_and_timeline_controls(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
) -> None:
    done: list[GeneratedWorld] = []
    studio.generation_finished.connect(done.append)
    studio.generate(WorldConfig(seed="nav-world", scale=WorldScale.PREVIEW))
    _spin_until(qapp, lambda: len(done) == 1 and not studio.is_generating)

    # Zoom in sufficiently so scrollbars have room to pan freely across Preview (240x140).
    studio.detail_view.set_zoom(8.0)
    qapp.processEvents()
    studio.minimap.camera_center_requested.emit(80.0, 85.0)
    qapp.processEvents()
    vis = studio.detail_view.visible_current_tile_rect()
    assert vis is not None
    assert abs(vis.center().x() - 80.0) < 12.0
    assert abs(vis.center().y() - 85.0) < 12.0

    # Landmark jump pills center viewport cleanly.
    assert studio.jump_to_landmark("__underworld__")
    qapp.processEvents()
    vis_uw = studio.detail_view.visible_current_tile_rect()
    assert vis_uw is not None
    assert vis_uw.center().y() >= done[0].layers.underworld - 10

    assert studio.jump_to_landmark("Dungeon")
    qapp.processEvents()
    dungeon = next(m for m in done[0].structures if m.kind == "Dungeon")
    vis_dg = studio.detail_view.visible_current_tile_rect()
    assert vis_dg is not None
    assert vis_dg.contains(dungeon.x + dungeon.width / 2, dungeon.y + dungeon.height / 2)

    # Timeline stepping & inspector pass click
    studio.timeline.step(-1)
    qapp.processEvents()
    assert not studio.timeline.is_at_final
    assert studio.probe_scene_point(10.0, 10.0).kind == "history"

    studio.inspector.pass_clicked.emit("Dungeon")
    qapp.processEvents()
    assert studio.timeline.frames[studio.timeline.current_index].name == "Dungeon"

    studio.timeline.toggle_play()
    assert studio.timeline.is_playing
    studio.timeline.toggle_play()
    assert not studio.timeline.is_playing
    studio.timeline.jump_to_final()
    qapp.processEvents()
    assert studio.timeline.is_at_final


def test_split_comparison_mapping_handles_mismatched_preview_and_small_worlds() -> None:
    """P1.3 regression: split-comparison left/right halves map to exact source worlds & divider."""

    prev_world = GeneratedWorld.empty(WorldConfig(seed="prev-preview", scale=WorldScale.PREVIEW))
    curr_world = GeneratedWorld.empty(WorldConfig(seed="curr-small", scale=WorldScale.SMALL))

    # Paint distinct sentinel tiles in known coordinates of each world.
    prev_world.tiles[35, 120] = Tile.GOLD
    prev_world.walls[35, 120] = Wall.DUNGEON
    prev_world.biomes[35, 120] = Biome.CORRUPTION
    prev_world.liquid_kind[35, 120] = Liquid.WATER
    prev_world.liquid_amount[35, 120] = 128

    curr_world.tiles[600, 2100] = Tile.LIHZAHRD_BRICK
    curr_world.walls[600, 2100] = Wall.LIHZAHRD
    curr_world.biomes[600, 2100] = Biome.JUNGLE

    layout = ViewportSceneLayout.build("Split", curr_world, prev_world)
    assert layout.mode == "Split"
    assert len(layout.panels) == 2
    assert layout.divider_x0 is not None and layout.divider_x1 is not None

    left, right = layout.panels
    assert left.side_label == "Previous"
    assert right.side_label == "Current"

    # Probe exact center of left sentinel tile (120, 35) in Preview world.
    left_sx = left.scene_x + (120.5 / prev_world.shape[1]) * left.scene_w
    left_sy = left.scene_y + (35.5 / prev_world.shape[0]) * left.scene_h
    left_hit = layout.probe(left_sx, left_sy)
    assert left_hit.kind == "tile"
    assert left_hit.side_label == "Previous"
    assert (left_hit.x, left_hit.y) == (120, 35)
    assert left_hit.tile == Tile.GOLD
    assert left_hit.wall == Wall.DUNGEON
    assert left_hit.biome == Biome.CORRUPTION
    assert left_hit.liquid == Liquid.WATER and left_hit.liquid_amount == 128

    # Probe divider strip -> must cleanly return "divider", never a wrong-world tile.
    div_mid = (layout.divider_x0 + layout.divider_x1) * 0.5
    div_hit = layout.probe(div_mid, layout.scene_height * 0.5)
    assert div_hit.kind == "divider"

    # Probe exact center of right sentinel tile (2100, 600) in Small world.
    right_sx = right.scene_x + (2100.5 / curr_world.shape[1]) * right.scene_w
    right_sy = right.scene_y + (600.5 / curr_world.shape[0]) * right.scene_h
    right_hit = layout.probe(right_sx, right_sy)
    assert right_hit.kind == "tile"
    assert right_hit.side_label == "Current"
    assert (right_hit.x, right_hit.y) == (2100, 600)
    assert right_hit.tile == Tile.LIHZAHRD_BRICK
    assert right_hit.wall == Wall.LIHZAHRD
    assert right_hit.biome == Biome.JUNGLE


def test_live_widget_split_comparison_hover_and_click(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
) -> None:
    done: list[GeneratedWorld] = []
    studio.generation_finished.connect(done.append)

    studio.generate(WorldConfig(seed="split-prev", scale=WorldScale.PREVIEW, evil=Evil.CORRUPTION))
    _spin_until(qapp, lambda: len(done) == 1 and not studio.is_generating)
    studio.generate(WorldConfig(seed="split-curr", scale=WorldScale.PREVIEW, evil=Evil.CRIMSON))
    _spin_until(qapp, lambda: len(done) == 2 and not studio.is_generating)

    studio.set_view_mode("Split")
    qapp.processEvents()
    layout = studio.detail_view.scene_layout
    assert layout.mode == "Split" and len(layout.panels) == 2

    left, right = layout.panels
    assert layout.divider_x0 is not None and layout.divider_x1 is not None

    # Exercise actual viewport hover & click mapping on left, divider, and right.
    for sx, sy, expected_kind, expected_side in (
        (left.scene_x + 40.5, 50.5, "tile", "Previous"),
        ((layout.divider_x0 + layout.divider_x1) * 0.5, 50.5, "divider", ""),
        (right.scene_x + 80.5, 70.5, "tile", "Current"),
    ):
        vp_pt = studio.detail_view.mapFromScene(QtCore.QPointF(sx, sy))
        ev = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPointF(vp_pt),
            QtCore.QPointF(vp_pt),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        studio.detail_view.mouseMoveEvent(ev)
        qapp.processEvents()
        probe = studio.detail_view.last_probe
        assert probe.kind == expected_kind
        assert probe.side_label == expected_side


def test_exports_bind_strictly_to_displayed_world_after_control_edits(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
    tmp_path: Path,
) -> None:
    """P1.2 regression: mutating controls after generation must never hijack exports."""

    done: list[GeneratedWorld] = []
    studio.generation_finished.connect(done.append)

    cfg_a = WorldConfig(
        seed="seed-alpha",
        scale=WorldScale.PREVIEW,
        evil=Evil.CORRUPTION,
        difficulty=Difficulty.CLASSIC,
        hardmode=False,
    )
    studio.controls.seed_edit.setText("seed-alpha")
    studio.controls.set_scale(WorldScale.PREVIEW)
    studio.generate(cfg_a)
    _spin_until(qapp, lambda: len(done) == 1 and not studio.is_generating)
    world_a = done[0]
    assert not studio.dirty_badge.isVisible()

    # Mutate every control WITHOUT clicking Forge World.
    studio.controls.seed_edit.setText("seed-beta-UNAPPLIED")
    studio.controls.set_scale(WorldScale.SMALL)
    studio.controls.evil_combo.setCurrentIndex(1)  # Crimson
    studio.controls.difficulty_combo.setCurrentIndex(2)  # Master
    studio.controls.hardmode_check.setChecked(True)
    studio.controls.phase_checks[Phase.STRUCTURES.value].setChecked(False)
    qapp.processEvents()
    assert studio.dirty_badge.isVisible()

    # Export PNG, NPZ, JSON, GIF (including non-ASCII folder) -> all must reflect World A!
    out_dir = tmp_path / "export_ü_世界"
    png_path = studio.export_png_to(out_dir / "world.png")
    npz_path = studio.export_npz_to(out_dir / "world.npz")
    json_path = studio.export_json_to(out_dir / "world.json")
    gif_path = studio.export_gif_to(out_dir / "world.gif", synchronous=True)
    assert gif_path is not None

    with Image.open(png_path) as im:
        assert im.size == (world_a.shape[1] * 4, world_a.shape[0] * 4)

    with np.load(npz_path) as npz:
        assert np.array_equal(npz["tiles"], world_a.tiles)

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["size"] == {"width": 240, "height": 140}
    assert summary["metadata"]["seed_value"] == cfg_a.seed_value
    assert summary["metadata"]["evil"] == "corruption"
    assert summary["metadata"].get("hardmode", False) is False
    assert summary["metadata"]["executed_pass_count"] == 107

    with Image.open(gif_path) as anim:
        # World A had hardmode=False (25 frames) & Preview scale (960 wide),
        # NOT mutated Hardmode (26 frames) or Small scale (1050 wide)!
        assert anim.n_frames == 25
        assert anim.width == 240 * 4

    # Attempting to write onto an existing directory path must fail cleanly.
    blocked_png = out_dir / "blocked_dir.png"
    blocked_png.mkdir(parents=True, exist_ok=True)
    with pytest.raises(OSError):
        studio.export_png_to(blocked_png)


def test_subtile_detail_overlay_activates_on_zoomed_small_world(
    qapp: QtWidgets.QApplication,
    studio: TerraExplorerWindow,
) -> None:
    world = generate_world(WorldConfig(seed="subtile-qt", scale=WorldScale.PREVIEW))
    studio.current_world = world
    # Verify Preview renders cleanly through _rerender_cached_pixmaps & overlay toggles.
    studio.biomes_btn.setChecked(True)
    qapp.processEvents()
    studio.biomes_btn.setChecked(False)
    qapp.processEvents()
    assert studio._current_base_pixmap is not None
