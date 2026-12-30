import threading
import time

import numpy as np
import pytest

from terraexplorer.config import Evil, WorldConfig
from terraexplorer.generation import advance_biome_spread
from terraexplorer.model import GeneratedWorld
from terraexplorer.passes import Phase
from terraexplorer.pipeline import GenerationCancelledError, TerraExplorerPipeline, generate_world
from terraexplorer.tiles import Biome, Liquid, Tile, Wall


class OffsetRng:
    """Deterministic spread RNG that always chooses one requested offset."""

    def __init__(self, dx: int) -> None:
        self.dx = dx

    def integers(self, low: int, high: int, *, size: tuple[int, int]):
        del low, high
        offsets = np.zeros(size, dtype=np.int64)
        offsets[:, 1] = self.dx
        return offsets

    @staticmethod
    def random(shape):
        return np.zeros(shape)


def test_generation_is_deterministic_and_uses_independent_arrays() -> None:
    first = generate_world(WorldConfig(seed="repeatable"))
    second = generate_world(WorldConfig(seed="repeatable"))

    for name in ("tiles", "walls", "liquid_amount", "liquid_kind", "biomes", "surface"):
        assert np.array_equal(getattr(first, name), getattr(second, name)), name
    assert first.tiles.dtype == np.uint8
    assert first.surface.dtype == np.int16
    assert not np.shares_memory(first.tiles, first.walls)
    assert len(first.pass_results) == 107


def test_different_seeds_change_the_world() -> None:
    first = generate_world(WorldConfig(seed="alpha"))
    second = generate_world(WorldConfig(seed="beta"))

    assert not np.array_equal(first.tiles, second.tiles)


def test_one_ore_from_each_alternative_pair_is_selected() -> None:
    world = generate_world(WorldConfig(seed="ores"))
    selected = {int(tile) for tile in world.metadata["selected_ore_ids"]}
    pairs = (
        (Tile.COPPER, Tile.TIN),
        (Tile.IRON, Tile.LEAD),
        (Tile.SILVER, Tile.TUNGSTEN),
        (Tile.GOLD, Tile.PLATINUM),
    )

    for pair in pairs:
        present = {int(tile) for tile in pair if np.any(world.tiles == tile)}
        assert len(selected & {int(tile) for tile in pair}) == 1
        assert present == selected & {int(tile) for tile in pair}


@pytest.mark.parametrize(
    ("evil", "present", "absent"),
    (
        (Evil.CORRUPTION, Biome.CORRUPTION, Biome.CRIMSON),
        (Evil.CRIMSON, Biome.CRIMSON, Biome.CORRUPTION),
    ),
)
def test_world_evil_is_a_real_generation_choice(evil: Evil, present: Biome, absent: Biome) -> None:
    world = generate_world(WorldConfig(seed="evil-layout", evil=evil))

    assert np.any(world.biomes == present)
    assert not np.any(world.biomes == absent)


def test_researched_biome_geometry_is_present_in_generated_world() -> None:
    world = generate_world(WorldConfig(seed="researched-landscape-no-ocean", evil=Evil.CRIMSON))
    midpoint = world.shape[1] // 2
    snow_x = int(world.metadata["snow_x"])
    jungle_x = int(world.metadata["jungle_x"])
    desert_x = int(world.metadata["desert_x"])

    assert world.metadata["ocean_cave_generated"] is False
    assert (snow_x < midpoint) != (jungle_x < midpoint)
    assert (desert_x < midpoint) == (jungle_x < midpoint)
    assert abs(desert_x - jungle_x) >= round(world.shape[1] * 0.18)

    surface_width = np.count_nonzero(world.biomes[world.layers.world_surface + 4] == Biome.SNOW)
    underground_width = np.count_nonzero(world.biomes[world.layers.rock_layer + 20] == Biome.SNOW)
    assert surface_width > underground_width

    jungle_band = world.tiles[
        world.layers.rock_layer : world.layers.underworld,
        jungle_x - 20 : jungle_x + 20,
    ]
    assert np.count_nonzero(jungle_band == Tile.MUD) > 100


def test_hardmode_adds_hallow_and_a_post_generation_pass() -> None:
    world = generate_world(WorldConfig(seed="hardmode", hardmode=True))

    assert np.any(world.biomes == Biome.HALLOW)
    assert world.metadata["hardmode"] is True
    assert world.metadata["difficulty"] == "classic"
    assert world.metadata["evil"] == "corruption"
    assert world.metadata["executed_pass_count"] == 108
    assert len(world.pass_results) == 108
    assert world.pass_results[-1].name == "Hardmode V Transformation"


def test_showcase_structures_are_real_world_state() -> None:
    world = generate_world(WorldConfig(seed="TerraExplorer", hardmode=True))
    marker_kinds = {marker.kind for marker in world.structures}

    assert {
        "Aether",
        "Dungeon",
        "Floating island",
        "Jungle temple",
        "Pyramid",
        "Ruined house",
        "Underground cabin",
    } <= marker_kinds
    assert np.any(world.tiles == Tile.OBSIDIAN_BRICK)
    assert np.any(world.tiles == Tile.HELLFORGE)
    assert np.any(world.tiles == Tile.SKY_BRICK)
    assert np.any(world.tiles == Tile.CLOUD)
    assert np.any(world.tiles == Tile.RAIN_CLOUD)
    assert np.any(world.tiles == Tile.GEM_TREE)
    assert np.any(world.tiles == Tile.MINECART_TRACK)
    assert world.metadata["minecart_track_count"] >= 1
    assert any(marker.kind == "Minecart track" for marker in world.structures)
    assert world.metadata["underground_cabin_count"] >= 1

    cabins = [marker for marker in world.structures if marker.kind == "Underground cabin"]
    for cabin in cabins:
        for marker in world.structures:
            if marker is cabin:
                continue
            assert not (
                cabin.x < marker.x + marker.width
                and cabin.x + cabin.width > marker.x
                and cabin.y < marker.y + marker.height
                and cabin.y + cabin.height > marker.y
            )

    for island in (marker for marker in world.structures if marker.kind == "Floating island"):
        island_liquid = world.liquid_amount[
            island.y : island.y + island.height,
            island.x : island.x + island.width,
        ]
        assert not np.any(island_liquid)

    rows = np.arange(world.shape[0])[:, None]
    sky_water = (
        (world.liquid_kind == Liquid.WATER)
        & (world.liquid_amount > 0)
        & (rows < world.surface[None, :])
    )
    assert np.any(sky_water)

    pyramid = next(marker for marker in world.structures if marker.kind == "Pyramid")
    pyramid_x = pyramid.x + pyramid.width // 2
    assert pyramid.y > world.surface[pyramid_x]
    pyramid_tiles = world.tiles[
        pyramid.y : pyramid.y + pyramid.height,
        pyramid.x : pyramid.x + pyramid.width,
    ]
    passage_columns = np.flatnonzero(np.any(pyramid_tiles == Tile.AIR, axis=0))
    assert np.ptp(passage_columns) > 4

    aether = next(marker for marker in world.structures if marker.kind == "Aether")
    aether_x = aether.x + aether.width // 2
    jungle_x = int(world.metadata["jungle_x"])
    assert (aether_x < world.shape[1] // 5) == (jungle_x < world.shape[1] // 2)

    temple = next(marker for marker in world.structures if marker.kind == "Jungle temple")
    temple_state = np.isin(
        world.tiles[
            temple.y : temple.y + temple.height,
            temple.x : temple.x + temple.width,
        ],
        (Tile.LIHZAHRD_BRICK, Tile.TRAP, Tile.ALTAR),
    ) | (
        world.walls[
            temple.y : temple.y + temple.height,
            temple.x : temple.x + temple.width,
        ]
        == Wall.LIHZAHRD
    )
    assert np.count_nonzero(temple_state) > temple.width * 3
    assert np.any(world.tiles == Tile.TRAP)
    assert np.any(world.tiles == Tile.ALTAR)

    lava_level = int(world.metadata["underworld_lava_level"])
    underworld_lava = (world.liquid_kind[lava_level:] == Liquid.LAVA) & (
        world.liquid_amount[lava_level:] > 0
    )
    assert np.count_nonzero(underworld_lava) > world.shape[1]
    ruined_houses = [marker for marker in world.structures if marker.kind == "Ruined house"]
    assert ruined_houses
    assert all(world.shape[1] // 5 < marker.x < world.shape[1] * 4 // 5 for marker in ruined_houses)
    submerged_house = np.isin(
        world.tiles,
        (Tile.OBSIDIAN_BRICK, Tile.HELLSTONE_BRICK),
    ) & (rows >= lava_level)
    assert np.any(submerged_house)


def test_reference_minibiomes_have_bounds_and_ocean_cave_state() -> None:
    world = generate_world(WorldConfig(seed="Ash Compass"))
    marker_kinds = {marker.kind for marker in world.structures}

    assert {
        "Glowing mushroom",
        "Granite biome",
        "Hive",
        "Marble biome",
        "Underground ocean",
    } <= marker_kinds
    assert world.metadata["ocean_cave_generated"] is True

    ocean = next(marker for marker in world.structures if marker.kind == "Underground ocean")
    ocean_slice = (
        slice(ocean.y, ocean.y + ocean.height),
        slice(ocean.x, ocean.x + ocean.width),
    )
    assert np.any(world.biomes[ocean_slice] == Biome.OCEAN)
    assert np.any(world.liquid_kind[ocean_slice] == Liquid.WATER)
    assert np.any(world.walls[ocean_slice] == Wall.SANDSTONE)
    assert (ocean.x < world.shape[1] // 2) == (world.metadata["dungeon_side"] == "left")


def test_biome_spread_stops_at_world_boundaries() -> None:
    world = generate_world(WorldConfig(seed="spread-boundary", evil=Evil.CORRUPTION))
    world.tiles[:] = Tile.GRASS
    world.biomes[:] = Biome.FOREST
    world.tiles[10, 0] = Tile.CORRUPT_GRASS
    world.biomes[10, 0] = Biome.CORRUPTION

    advance_biome_spread(world, OffsetRng(dx=1))

    assert world.biomes[10, 1] == Biome.CORRUPTION
    assert world.biomes[10, -1] == Biome.FOREST


def test_hardmode_spread_reaches_three_tiles_without_crossing_hallow() -> None:
    world = GeneratedWorld.empty(WorldConfig(seed="spread-range", evil=Evil.CORRUPTION))
    world.tiles[:] = Tile.STONE
    world.biomes[:] = Biome.FOREST
    world.metadata["hardmode"] = True
    world.tiles[10, 3] = Tile.EBONSTONE
    world.biomes[10, 3] = Biome.CORRUPTION
    world.tiles[10, 7] = Tile.PEARLSTONE
    world.biomes[10, 7] = Biome.HALLOW

    advance_biome_spread(world, OffsetRng(dx=3))

    assert world.biomes[10, 6] == Biome.CORRUPTION
    assert world.tiles[10, 7] == Tile.PEARLSTONE
    assert world.biomes[10, 7] == Biome.HALLOW


@pytest.mark.parametrize("defense", ("sunflower", "chlorophyte"))
def test_reference_infection_defenses_block_nearby_evil_conversion(defense: str) -> None:
    world = GeneratedWorld.empty(WorldConfig(seed=f"spread-{defense}"))
    world.tiles[:] = Tile.STONE
    world.biomes[:] = Biome.FOREST
    world.metadata["hardmode"] = True
    world.tiles[10, 3] = Tile.EBONSTONE
    world.biomes[10, 3] = Biome.CORRUPTION
    if defense == "sunflower":
        world.tiles[8, 6] = Tile.SUNFLOWER
    else:
        world.tiles[8, 5:8] = Tile.CHLOROPHYTE

    advance_biome_spread(world, OffsetRng(dx=3))

    assert world.tiles[10, 6] == Tile.STONE
    assert world.biomes[10, 6] == Biome.FOREST


def test_chlorophyte_does_not_block_hallow_conversion() -> None:
    world = GeneratedWorld.empty(WorldConfig(seed="spread-hallow-chlorophyte"))
    world.tiles[:] = Tile.STONE
    world.biomes[:] = Biome.FOREST
    world.metadata["hardmode"] = True
    world.tiles[10, 3] = Tile.PEARLSTONE
    world.biomes[10, 3] = Biome.HALLOW
    world.tiles[8, 5:8] = Tile.CHLOROPHYTE

    advance_biome_spread(world, OffsetRng(dx=3))

    assert world.tiles[10, 6] == Tile.PEARLSTONE
    assert world.biomes[10, 6] == Biome.HALLOW


def test_biome_labels_without_infected_material_do_not_spread() -> None:
    class ZeroRng:
        @staticmethod
        def random(shape):
            return np.zeros(shape)

    world = GeneratedWorld.empty(WorldConfig(seed="spread-source"))
    world.tiles[:] = Tile.GRASS
    world.biomes[:] = Biome.FOREST
    world.biomes[10, 3] = Biome.CORRUPTION

    advance_biome_spread(world, ZeroRng())

    assert world.biomes[10, 4] == Biome.FOREST


def test_phase_controls_skip_optional_pass_groups() -> None:
    enabled = tuple(phase.value for phase in Phase if phase is not Phase.STRUCTURES)
    world = generate_world(WorldConfig(seed="phase-control", enabled_phases=enabled))

    marker_kinds = {marker.kind for marker in world.structures}
    assert not (
        marker_kinds
        & {
            "Dungeon",
            "Jungle temple",
            "Underground cabin",
            "Spider cave",
            "Gem cave",
            "Minecart track",
        }
    )
    assert not np.any(world.tiles == Tile.HELLFORGE)
    disabled = [result for result in world.pass_results if result.phase == Phase.STRUCTURES]
    assert disabled
    assert all("disabled" in result.note for result in disabled)


def test_hardmode_spread_never_converts_buried_dirt_to_stone() -> None:
    world = GeneratedWorld.empty(WorldConfig(seed="no-dirt-to-stone", evil=Evil.CORRUPTION))
    world.tiles[:] = Tile.DIRT
    world.tiles[:5, :] = Tile.AIR
    world.surface[:] = 5
    world.biomes[:] = Biome.FOREST
    world.metadata["hardmode"] = True
    # Put Ebonstone deep inside solid buried Dirt and Corrupt Grass on the exposed top.
    world.tiles[30, 30] = Tile.EBONSTONE
    world.biomes[30, 30] = Biome.CORRUPTION
    world.tiles[5, 30] = Tile.CORRUPT_GRASS
    world.biomes[5, 30] = Biome.CORRUPTION

    rng = np.random.default_rng(1234)
    advance_biome_spread(world, rng, iterations=12, grow_thorns=False)

    # Buried Dirt around (30, 30) must NEVER turn into Ebonstone.
    assert np.count_nonzero(world.tiles == Tile.EBONSTONE) == 1
    # Exposed surface Dirt along row 5 grows Corrupt Grass via SpreadGrass.
    assert np.count_nonzero(world.tiles[5, :] == Tile.CORRUPT_GRASS) > 3


def test_hardmode_spread_preserves_distinct_biome_material_variants() -> None:
    world = GeneratedWorld.empty(WorldConfig(seed="material-variants", evil=Evil.CORRUPTION))
    world.tiles[:] = Tile.AIR
    world.biomes[:] = Biome.FOREST
    world.metadata["hardmode"] = True
    hosts = (
        Tile.STONE,
        Tile.SAND,
        Tile.HARDENED_SAND,
        Tile.SANDSTONE,
        Tile.ICE,
        Tile.JUNGLE_GRASS,
    )
    expected_evil = (
        Tile.EBONSTONE,
        Tile.EBONSAND,
        Tile.CORRUPT_HARDENED_SAND,
        Tile.CORRUPT_SANDSTONE,
        Tile.PURPLE_ICE,
        Tile.CORRUPT_JUNGLE_GRASS,
    )
    expected_hallow = (
        Tile.PEARLSTONE,
        Tile.PEARLSAND,
        Tile.HALLOW_HARDENED_SAND,
        Tile.HALLOW_SANDSTONE,
        Tile.PINK_ICE,
        Tile.JUNGLE_GRASS,  # Hallow never converts Jungle Grass
    )
    for idx, host in enumerate(hosts):
        row = 10 + idx * 10
        world.tiles[row, 10] = Tile.EBONSTONE
        world.biomes[row, 10] = Biome.CORRUPTION
        world.tiles[row, 13] = host
        world.tiles[row, 40] = Tile.PEARLSTONE
        world.biomes[row, 40] = Biome.HALLOW
        world.tiles[row, 43] = host

    advance_biome_spread(world, OffsetRng(dx=3))

    for idx, (e_tile, h_tile) in enumerate(zip(expected_evil, expected_hallow, strict=True)):
        row = 10 + idx * 10
        assert world.tiles[row, 13] == e_tile
        assert world.tiles[row, 43] == h_tile


def test_chlorophyte_grows_in_mud_and_purifies_nearby_evil() -> None:
    world = GeneratedWorld.empty(WorldConfig(seed="chloro-active", evil=Evil.CORRUPTION))
    world.tiles[:] = Tile.MUD
    world.biomes[:] = Biome.JUNGLE
    world.metadata["hardmode"] = True
    world.tiles[40, 40] = Tile.CHLOROPHYTE
    world.tiles[40, 43] = Tile.EBONSTONE
    world.biomes[40, 43] = Biome.CORRUPTION

    rng = np.random.default_rng(77)
    advance_biome_spread(world, rng, iterations=20, grow_thorns=False)

    assert np.count_nonzero(world.tiles == Tile.CHLOROPHYTE) > 1
    assert world.tiles[40, 43] == Tile.STONE


def test_terrain_baseline_cannot_be_disabled_by_api_callers() -> None:
    world = generate_world(WorldConfig(seed="required-terrain", enabled_phases=()))

    assert np.any(world.tiles != Tile.AIR)
    terrain_results = [result for result in world.pass_results if result.phase == Phase.TERRAIN]
    assert terrain_results
    assert all("disabled" not in result.note for result in terrain_results)


def test_progress_and_cancellation_are_cooperative() -> None:
    cancel = threading.Event()
    events = []

    def on_progress(event) -> None:
        events.append(event)
        if event.finished:
            cancel.set()

    with pytest.raises(GenerationCancelledError):
        TerraExplorerPipeline().generate(WorldConfig(seed="cancel"), on_progress, cancel)

    assert events[0].finished is False
    assert events[-1].finished is True


def test_small_mid_pass_cancellation_stops_promptly() -> None:
    from terraexplorer.config import WorldScale

    cancel = threading.Event()
    cancel_set_at = [0.0]

    def on_progress(event) -> None:
        if not event.finished and event.spec.name == "Small Holes":
            timer = threading.Timer(
                0.04,
                lambda: (cancel_set_at.__setitem__(0, time.perf_counter()), cancel.set()),
            )
            timer.daemon = True
            timer.start()

    with pytest.raises(GenerationCancelledError):
        TerraExplorerPipeline().generate(
            WorldConfig(seed="small-mid-cancel", scale=WorldScale.SMALL),
            on_progress,
            cancel,
        )

    assert cancel_set_at[0] > 0.0
    assert (time.perf_counter() - cancel_set_at[0]) < 0.5


def test_preview_generation_has_no_runaway_regression() -> None:
    started = time.perf_counter()
    generate_world(WorldConfig(seed="performance-smoke"))

    # Coverage and shared CI runners add substantial overhead. Fine-grained
    # timing belongs to `terraexplorer benchmark`; this only catches a runaway.
    assert time.perf_counter() - started < 10.0
