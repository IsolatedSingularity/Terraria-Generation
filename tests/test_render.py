import json

import numpy as np
from PIL import Image

from scripts.generate_media import _spawn_heat_scores
from terraexplorer.config import WorldConfig
from terraexplorer.model import GeneratedWorld, LayerDepths
from terraexplorer.pipeline import generate_world
from terraexplorer.render import (
    render_overview,
    render_region,
    render_world,
    save_generation_gif,
    save_npz,
    save_png,
    summary_json,
)
from terraexplorer.tiles import Tile


def test_renderer_and_png_export(tmp_path) -> None:
    world = generate_world(WorldConfig(seed="render"))
    image = render_world(world, scale=2, biome_overlay=True, layer_lines=True, markers=True)
    output = save_png(world, tmp_path / "world.png", scale=2, markers=True)

    assert image.mode == "RGB"
    assert image.size == (world.shape[1] * 2, world.shape[0] * 2)
    with Image.open(output) as saved:
        assert saved.size == image.size


def test_numpy_and_json_exports_are_machine_readable(tmp_path) -> None:
    world = generate_world(WorldConfig(seed="numpy"))
    output = save_npz(world, tmp_path / "world.npz")

    with np.load(output) as archive:
        assert set(archive.files) == {
            "tiles",
            "walls",
            "liquid_amount",
            "liquid_kind",
            "biomes",
            "surface",
            "metadata",
        }
        assert np.array_equal(archive["tiles"], world.tiles)

    summary = json.loads(summary_json(world))
    assert summary["size"] == {"width": 240, "height": 140}
    assert len(summary["passes"]) == 107


def test_generation_gif_contains_real_milestones(tmp_path) -> None:
    output = save_generation_gif(WorldConfig(seed="animation"), tmp_path / "generation.gif")

    with Image.open(output) as animation:
        assert animation.n_frames == 25
        animation.seek(0)
        first = np.asarray(animation.convert("RGB"))
        animation.seek(animation.n_frames - 1)
        last = np.asarray(animation.convert("RGB"))
        assert not np.array_equal(first, last)
        assert animation.info["duration"] == 2000


def test_hardmode_gif_includes_post_generation_transformation(tmp_path) -> None:
    output = save_generation_gif(
        WorldConfig(seed="hardmode-animation", hardmode=True),
        tmp_path / "hardmode.gif",
    )

    with Image.open(output) as animation:
        assert animation.n_frames == 26


def test_spawn_heat_scores_are_normalized_ground_candidate_mass() -> None:
    world = generate_world(WorldConfig(seed="spawn-heat"))
    scores = _spawn_heat_scores(world)

    assert scores.shape == world.shape
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    # A world spawn point is not a permanently safe zone without a player.
    # The replacement quantity is floor eligibility, conditional on an
    # appropriately positioned hypothetical player, not arbitrary suppression.
    assert not np.any(scores[world.tiles == 0])
    assert np.any(scores > 0)


def test_procedural_subtile_pixel_art_and_cave_ambient_occlusion() -> None:
    config = WorldConfig(seed="subtile-ao")
    base = GeneratedWorld.empty(config)
    h, w = 24, 24
    world = GeneratedWorld(
        config=config,
        tiles=np.full((h, w), Tile.DIRT, dtype=np.uint8),
        walls=np.zeros((h, w), dtype=np.uint8),
        liquid_amount=np.zeros((h, w), dtype=np.uint8),
        liquid_kind=np.zeros((h, w), dtype=np.uint8),
        biomes=np.ones((h, w), dtype=np.uint8),
        surface=np.full(w, 2, dtype=np.int16),
        layers=LayerDepths(2, 10, 22),
        metadata={},
        structures=[],
        pass_results=[],
    )
    del base
    world.tiles[8:14, 8:14] = Tile.AIR
    world.tiles[2:6, 2:6] = Tile.DUNGEON_BRICK
    world.tiles[10, 10] = Tile.TORCH

    # 1. Sub-tile 4x4 pixel art produces genuine internal detail inside a single tile.
    zoomed = np.asarray(render_world(world, scale=4, markers=False, material_texture=True))
    dirt_tile = zoomed[16 * 4 : 17 * 4, 16 * 4 : 17 * 4]
    brick_tile = zoomed[3 * 4 : 4 * 4, 3 * 4 : 4 * 4]
    assert np.unique(dirt_tile.reshape(-1, 3), axis=0).shape[0] >= 4
    assert np.unique(brick_tile.reshape(-1, 3), axis=0).shape[0] >= 3

    # 2. Cave ambient occlusion darkens deep interior rock relative to cave-bordering rock.
    flat = np.asarray(render_world(world, scale=1, markers=False, material_texture=False))
    cave_edge_luma = float(flat[11, 14].mean())
    deep_interior_luma = float(flat[11, 20].mean())
    assert cave_edge_luma > deep_interior_luma


def test_render_region_is_spatially_invariant_and_overview_preserves_aspect() -> None:
    world = generate_world(WorldConfig(seed="region-invariance"))
    full = np.asarray(render_world(world, scale=4, markers=False, layer_lines=False))
    sub = np.asarray(
        render_region(world, 36, 18, 124, 96, scale=4, markers=False, layer_lines=False)
    )
    expected = full[18 * 4 : 96 * 4, 36 * 4 : 124 * 4]
    assert sub.shape == expected.shape
    assert int(np.abs(sub.astype(int) - expected.astype(int)).max()) <= 1

    overview = render_overview(world, max_width=1400, markers=True)
    assert abs(overview.width / overview.height - world.shape[1] / world.shape[0]) < 0.02
