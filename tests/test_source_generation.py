from functools import lru_cache

import numpy as np
import pytest

from scripts.media_views import crop_world
from terraexplorer.config import Evil, WorldConfig, WorldScale
from terraexplorer.fidelity.structures import components
from terraexplorer.model import GeneratedWorld
from terraexplorer.pipeline import generate_world
from terraexplorer.source_generation import apply_meteorite, hardmode, terrain
from terraexplorer.spawn_opportunity import ground_candidate_mass
from terraexplorer.tiles import (
    CORRUPTION_TILES,
    CRIMSON_TILES,
    DUNGEON_TILES,
    DUNGEON_WALLS,
    Biome,
    Liquid,
    Tile,
    Wall,
)


def test_hardmode_native_width_and_inward_slope():
    world = GeneratedWorld.empty(WorldConfig(scale=WorldScale.SMALL))
    world.tiles[:] = Tile.STONE
    world.metadata["dungeon_side"] = "left"
    hardmode(world, np.random.default_rng(42))
    left, right = world.metadata["hardmode_origins"]
    assert 840 <= left < 1260 and 2520 < right <= 2940
    for y in (100, 500, 900):
        xs = np.flatnonzero(np.isin(world.biomes[y], (Biome.HALLOW, Biome.CORRUPTION)))
        assert 350 < len(xs) < 550
        assert abs(xs.min() - (left + 0.6 * y - 110)) < 35
        assert abs(xs.max() - (right - 0.6 * y + 110)) < 35


def test_crimson_small_chambers_spawn_and_protected_structures():
    world = generate_world(WorldConfig(seed=17, evil=Evil.CRIMSON, scale=WorldScale.SMALL))
    assert world.metadata["evil_initial_depth"] < world.layers.rock_layer + 250
    assert np.count_nonzero(world.tiles == Tile.CRIMSTONE) > 1000
    x, y = int(world.metadata["spawn_x"]), int(world.metadata["spawn_y"])
    assert world.tiles[y, x] == Tile.AIR
    major = [s for s in world.structures if s.kind in ("Dungeon", "Jungle temple")]
    assert len(major) == 2
    a, b = major
    assert a.x + a.width <= b.x or b.x + b.width <= a.x
    assert not np.any(world.liquid_amount[world.tiles != Tile.AIR])


@lru_cache(maxsize=3)
def small(seed):
    return generate_world(WorldConfig(seed=seed, scale=WorldScale.SMALL))


@pytest.mark.parametrize("seed", [1, 2, 314159265])
def test_native_terrain_bounds_and_extrema(seed):
    world = GeneratedWorld.empty(WorldConfig(seed=seed, scale=WorldScale.SMALL))
    terrain(world, None)
    assert 228 <= world.surface.min() <= world.surface.max() <= 312
    assert world.layers.world_surface == int(world.surface.max()) + 25
    assert (world.layers.rock_layer - world.layers.world_surface) % 6 == 0
    assert world.layers.world_surface < world.layers.rock_layer < world.layers.underworld
    # Broad flat bands and directional runs replace sine-wave terrain.
    assert np.count_nonzero(np.diff(world.surface) == 0) > 1000
    assert not np.shares_memory(world.surface, world.tiles)


@pytest.mark.parametrize("seed", [1, 2, 314159265])
def test_small_major_structures_connected_bounded_and_dry(seed):
    world = small(seed)
    assert len(world.pass_results) == 107
    assert all(
        0 <= s.x < s.x + s.width <= world.shape[1] and 0 <= s.y < s.y + s.height <= world.shape[0]
        for s in world.structures
    )
    assert {"Dungeon", "Jungle temple"} <= {s.kind for s in world.structures}
    assert 10 <= world.metadata["temple_room_count"] <= 15
    for kind, tiles_tuple, walls_tuple in (
        ("Dungeon", DUNGEON_TILES, DUNGEON_WALLS),
        ("Jungle temple", (Tile.LIHZAHRD_BRICK,), (Wall.LIHZAHRD,)),
    ):
        marker = next(s for s in world.structures if s.kind == kind)
        assert 0 < marker.x < marker.x + marker.width < world.shape[1]
        assert 0 < marker.y < marker.y + marker.height < world.shape[0]
        mask = np.isin(world.tiles, tiles_tuple) | np.isin(world.walls, walls_tuple)
        yy, xx = np.nonzero(mask)
        assert xx.min() >= marker.x and xx.max() < marker.x + marker.width
        assert yy.min() >= marker.y and yy.max() < marker.y + marker.height
        groups = components(mask)
        assert max(map(len, groups)) / np.count_nonzero(mask) > 0.99
        traversable = np.isin(world.walls, walls_tuple) & np.isin(
            world.tiles,
            (
                Tile.AIR,
                Tile.PLATFORM,
                Tile.CHEST,
                Tile.POT,
                Tile.TRAP,
                Tile.ALTAR,
                Tile.SPIKE,
                Tile.TORCH,
            ),
        )
        groups = components(traversable)
        assert max(map(len, groups)) / np.count_nonzero(traversable) > 0.90
    assert not np.any(world.liquid_amount[world.tiles != Tile.AIR])
    assert np.all(world.liquid_kind[world.liquid_amount == 0] == Liquid.NONE)
    # Loose numerical guard on the measured ordinary-world cavern range.
    assert 0.55 < np.mean(world.tiles[500:1000, 350:-350] != Tile.AIR) < 0.80


def test_small_repeatability_and_crop_independence():
    first, second = small(1), generate_world(WorldConfig(seed=1, scale=WorldScale.SMALL))
    for name in ("tiles", "walls", "liquid_amount", "liquid_kind", "biomes", "surface"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    crop = crop_world(first, 1000, 200, 240, 140)
    assert crop.metadata["source_crop"] == [1000, 200, 1240, 340]
    assert crop.layers.world_surface == first.layers.world_surface - 200
    assert np.array_equal(crop.tiles, first.tiles[200:340, 1000:1240])
    assert not np.shares_memory(crop.tiles, first.tiles)


def test_spawn_mass_analytic_floor_clearance_liquid_and_no_world_spawn_bubble():
    world = GeneratedWorld.empty(WorldConfig())
    world.tiles[40:] = Tile.STONE
    mass = ground_candidate_mass(world)
    sky = round(world.layers.world_surface * 0.35)
    assert mass[40, 100] == 40 - sky
    assert mass[:40].sum() == 0
    world.metadata.update(spawn_x=100, spawn_y=38)
    assert np.array_equal(mass, ground_candidate_mass(world))
    world.tiles[38, 99] = Tile.STONE
    assert ground_candidate_mass(world)[40, 100] == 0
    world.tiles[38, 99] = Tile.AIR
    world.liquid_amount[39, 100] = 255
    world.liquid_kind[39, 100] = Liquid.LAVA
    assert ground_candidate_mass(world)[40, 100] == 0
    world.liquid_kind[38:40, 100] = Liquid.SHIMMER
    world.liquid_amount[38:40, 100] = 255
    assert ground_candidate_mass(world)[40, 100] == 0


def test_small_product_fidelity_ownership_and_rng_boundary():
    """Guard the P0.1 contract between source_generation and fidelity primitives."""
    from terraexplorer import source_generation
    from terraexplorer.fidelity.living_trees import LivingTreesReplay

    assert issubclass(source_generation._ProductTree, LivingTreesReplay)
    # Source-backed Small terrain resets its own UnifiedRandom from the normalized
    # seed rather than consuming the pipeline's per-pass NumPy stream.
    a = GeneratedWorld.empty(WorldConfig(seed=314159265, scale=WorldScale.SMALL))
    b = GeneratedWorld.empty(WorldConfig(seed=314159265, scale=WorldScale.SMALL))
    source_generation.terrain(a, np.random.default_rng(1))
    source_generation.terrain(b, np.random.default_rng(999999))
    assert np.array_equal(a.surface, b.surface)
    assert np.array_equal(a.tiles, b.tiles)
    assert a.layers == b.layers
    assert a.metadata["terrain_rng"] == "UnifiedRandom; reset from normalized seed"


def test_ocean_sky_dunes_aether_dungeon_and_meteorite_invariants():
    world = small(1)
    h, w = world.shape
    # 1. Ocean biome must never paint the empty sky above coastal sea level.
    sky_band = world.biomes[:120, :]
    assert not np.any(sky_band == Biome.OCEAN)

    # 2. Wind-sculpted dunes must be smooth (no spiky per-column barcode jumps).
    dx = int(world.metadata["desert_x"])
    desert_surf = world.surface[max(360, dx - 160) : min(w - 360, dx + 160)]
    assert float(np.abs(np.diff(desert_surf.astype(float))).mean()) < 1.5

    # 3. Aether sits in the outer Jungle-side fifth (WorldGen.cs:15736).
    sx, _sy = world.metadata["shimmer_position"]
    if world.metadata["dungeon_side"] == "left":
        assert sx >= round(w * 0.85)
    else:
        assert sx <= round(w * 0.15)

    # 4. Floating Lake exists with real sky water, and Dungeon reaches cavern depth.
    lakes = [s for s in world.structures if s.kind == "Floating lake"]
    assert len(lakes) == 1
    lake = lakes[0]
    assert np.any(
        world.liquid_kind[lake.y : lake.y + lake.height, lake.x : lake.x + lake.width]
        == Liquid.WATER
    )
    dungeon_marker = next(s for s in world.structures if s.kind == "Dungeon")
    assert dungeon_marker.height >= 550
    dungeon_mask = np.isin(world.tiles, DUNGEON_TILES) | np.isin(world.walls, DUNGEON_WALLS)
    assert np.count_nonzero(dungeon_mask) >= 75_000

    # 5. WorldGen.meteor crater is realistic (~35-55 tiles wide, not a 140-tile oval).
    clone_tiles = world.tiles.copy()
    world_copy = GeneratedWorld(
        config=world.config,
        tiles=clone_tiles,
        walls=world.walls.copy(),
        liquid_amount=world.liquid_amount.copy(),
        liquid_kind=world.liquid_kind.copy(),
        biomes=world.biomes.copy(),
        surface=world.surface.copy(),
        layers=world.layers,
        metadata=dict(world.metadata),
        structures=list(world.structures),
        pass_results=list(world.pass_results),
    )
    meteor = apply_meteorite(world_copy, w // 2 + 250, np.random.default_rng(7))
    assert 30 <= meteor.width <= 60
    assert np.any(world_copy.tiles == Tile.METEORITE)
    assert np.any(np.isin(world.tiles, CORRUPTION_TILES + CRIMSON_TILES))


def test_geological_deposits_moss_caves_biome_flora_and_cabins():
    world = small(1)
    # 1. Slush veins embedded strictly inside the Snow biome.
    slush_mask = world.tiles == Tile.SLUSH
    assert np.count_nonzero(slush_mask) > 200
    assert np.all(world.biomes[slush_mask] == Biome.SNOW)

    # 2. Regional cavern moss + glowing Neon Moss Caves.
    moss_mask = np.isin(
        world.tiles,
        (Tile.MOSS_GREEN, Tile.MOSS_BLUE, Tile.MOSS_RED, Tile.MOSS_PURPLE),
    )
    assert np.count_nonzero(moss_mask) > 100
    assert np.count_nonzero(world.tiles == Tile.MOSS_GLOW) > 40
    assert world.metadata.get("moss_cave_count", 0) >= 1

    # 3. Biome-distinct trees, multi-arm cacti, icicles, stalactites, and torches.
    for tile in (
        Tile.BOREAL_TREE,
        Tile.BOREAL_LEAF,
        Tile.MAHOGANY_TREE,
        Tile.MAHOGANY_LEAF,
        Tile.PALM_TREE,
        Tile.PALM_LEAF,
        Tile.CACTUS,
        Tile.ICICLE,
        Tile.STALACTITE,
        Tile.TORCH,
    ):
        assert np.any(world.tiles == tile), f"Expected {tile.name} in Small world"

    # 4. Biome-matched underground cabins and clear world spawn.
    assert world.metadata.get("underground_cabin_count", 0) >= 10
    sx, sy = int(world.metadata["spawn_x"]), int(world.metadata["spawn_y"])
    assert world.tiles[sy, sx] == Tile.AIR
