"""Source-informed Small-world algorithms grounded in Terraria 1.4.5.7.

These operate on TerraExplorer state, never imported oracle cells. Exact source
paths and departures are documented in docs/fidelity/ and docs/ROADMAP.md.
The compact Preview path in generation.py remains available for fast tests.
"""

from __future__ import annotations

import math

import numpy as np

from terraexplorer.cancellation import check_cancelled
from terraexplorer.config import Evil
from terraexplorer.fidelity.living_trees import LivingTreesReplay
from terraexplorer.fidelity.pass_snapshot import RAW_DTYPE
from terraexplorer.fidelity.structures import components
from terraexplorer.fidelity.unified_random import UnifiedRandom, int32
from terraexplorer.model import LayerDepths, StructureMarker
from terraexplorer.tiles import (
    CORRUPTION_TILES,
    CRIMSON_TILES,
    DUNGEON_TILES,
    INFECTED_TILE_MAP,
    Biome,
    Liquid,
    Tile,
    Wall,
)

_CARVABLE_SMALL = np.zeros(256, dtype=bool)
for _t in (
    Tile.DIRT,
    Tile.STONE,
    Tile.GRASS,
    Tile.MUD,
    Tile.SNOW,
    Tile.ICE,
    Tile.CLAY,
    Tile.SILT,
    Tile.SLUSH,
    Tile.HARDENED_SAND,
    Tile.SANDSTONE,
    Tile.JUNGLE_GRASS,
    Tile.MUSHROOM_GRASS,
    Tile.SAND,
    Tile.MOSS_GREEN,
    Tile.MOSS_BLUE,
    Tile.MOSS_RED,
    Tile.MOSS_PURPLE,
    Tile.MOSS_GLOW,
):
    _CARVABLE_SMALL[int(_t)] = True

_RUNNER_HOSTS = np.zeros(256, dtype=bool)
for _t in (Tile.DIRT, Tile.STONE, Tile.CLAY, Tile.SILT):
    _RUNNER_HOSTS[int(_t)] = True


def _host_lut(*tiles: Tile) -> np.ndarray:
    lut = np.zeros(256, dtype=bool)
    for tile in tiles:
        lut[int(tile)] = True
    return lut


_DIRT_HOST = _host_lut(Tile.DIRT)
_STONE_HOST = _host_lut(Tile.STONE)
_DIRT_STONE_HOST = _host_lut(Tile.DIRT, Tile.STONE)
_SNOW_ICE_HOST = _host_lut(Tile.SNOW, Tile.ICE)
_ASH_HOST = _host_lut(Tile.ASH)
_SHALLOW_ORE_HOST = _host_lut(Tile.DIRT, Tile.STONE, Tile.MUD, Tile.SNOW, Tile.ICE, Tile.CLAY)
_DEEP_ORE_HOST = _host_lut(Tile.STONE, Tile.MUD, Tile.ICE, Tile.DIRT)
_GEM_HOST = _host_lut(Tile.STONE, Tile.ICE)
_MOSS_VARIANTS = (Tile.MOSS_GREEN, Tile.MOSS_BLUE, Tile.MOSS_RED, Tile.MOSS_PURPLE)


def _conversion_lut(biome: Biome) -> np.ndarray:
    lut = np.zeros(256, dtype=np.uint8)
    for src, dst in INFECTED_TILE_MAP[biome].items():
        lut[int(src)] = int(dst)
    return lut


_BIOME_CONVERSION_LUTS = {
    biome: _conversion_lut(biome) for biome in (Biome.CORRUPTION, Biome.CRIMSON, Biome.HALLOW)
}


def _can_place(world, x: int, y: int, width: int, height: int, *, padding: int = 4) -> bool:
    left, top = x - padding, y - padding
    right, bottom = x + width + padding, y + height + padding
    if left < 1 or top < 1 or right >= world.shape[1] - 1 or bottom >= world.shape[0] - 1:
        return False
    for m in world.structures:
        if left < m.x + m.width and right > m.x and top < m.y + m.height and bottom > m.y:
            return False
    return True


def _add_clipped_marker(
    world, kind: str, x: int, y: int, width: int, height: int, symbol: str
) -> None:
    right = min(world.shape[1], x + width)
    bottom = min(world.shape[0], y + height)
    x = max(0, x)
    y = max(0, y)
    if right > x and bottom > y:
        world.structures.append(StructureMarker(kind, x, y, right - x, bottom - y, symbol))


def terrain(world, _rng):
    """TerrainPass feature walk, native Small limits and extrema-derived layers."""
    h, w = world.shape
    r = UnifiedRandom(int32(world.config.seed_value)).next
    surface = h * 0.3 * r(90, 110) * 0.005
    rock = (surface + h * 0.2) * r(90, 110) * 0.01
    rocks = np.empty(w, dtype=np.int16)
    feature, remaining = 0, 300
    for x in range(w):
        if remaining <= 0:
            feature, remaining = r(5), r(5, 40)
            if feature == 0:
                remaining *= int(r(5, 30) * 0.2)
        remaining -= 1
        if w * 0.45 < x < w * 0.55 and feature >= 3:
            feature = r(3)
        if w * 0.48 < x < w * 0.52:
            feature = 0
        if feature == 0:
            while r(7) == 0:
                surface += r(-1, 2)
        else:
            direction = -1 if feature in (1, 3) else 1
            while r(4 if feature < 3 else 2) == 0:
                surface += direction
            while r(10 if feature < 3 else (6 if feature == 3 else 5)) == 0:
                surface -= direction
        ceiling = h * (0.23 if x < 300 or x > w - 300 else 0.26)
        bounded = max(h * 0.19, min(ceiling, surface))
        if bounded != surface:
            remaining = 0
        surface = bounded
        while r(3) == 0:
            rock += r(-2, 3)
        rock += int(rock < surface + h * 0.06) - int(rock > surface + h * 0.35)
        world.surface[x] = int(surface)
        rocks[x] = math.ceil(rock)
    edge = w - 300
    excess = max(0, int(world.surface[edge - 1]) - round(h * 0.23))
    if excess:
        start = edge - 500
        world.surface[start:edge] -= np.linspace(0, excess, 500).astype(np.int16)
    surface_boundary = int(world.surface.max()) + 25
    rock_boundary = surface_boundary + int((rocks.max() - surface_boundary) / 6) * 6
    world.layers = LayerDepths(surface_boundary, rock_boundary, h - 200)
    yy = np.arange(h)[:, None]
    world.tiles[:] = np.where(
        yy < world.surface, Tile.AIR, np.where(yy < rocks, Tile.DIRT, Tile.STONE)
    )
    world.biomes[:] = np.where(yy < world.surface, Biome.SKY, Biome.FOREST)
    world.biomes[h - 200 :] = Biome.UNDERWORLD
    water = (rock_boundary + h) // 2 + r(-100, 20)
    world.metadata.update(
        surface_low=int(world.surface.min()),
        surface_high=int(world.surface.max()),
        rock_high=int(rocks.max()),
        water_line=water,
        lava_line=water + r(50, 80),
        generation_model="source-backed Small / Terraria 1.4.5.7",
        terrain_rng="UnifiedRandom; reset from normalized seed",
    )


def reset(world, rng):
    from terraexplorer.generation import reset as legacy_reset

    legacy_reset(world, rng)
    w = world.shape[1]
    left = world.metadata["dungeon_side"] == "left"
    dungeon_x = int(rng.integers(round(w * 0.12), round(w * 0.20)))
    world.metadata["dungeon_x"] = dungeon_x if left else w - dungeon_x
    world.metadata["snow_x"] = int(w * (0.27 if left else 0.73) + rng.integers(-120, 121))
    world.metadata["jungle_x"] = int(w * (0.74 if left else 0.26) + rng.integers(-140, 141))


def dunes(world, rng):
    """Smooth wind-sculpted quadratic desert dunes (DunesBiome.cs:81-179)."""
    h, w = world.shape
    center = int(world.metadata["desert_x"])
    half_width = int(rng.integers(190, 250))
    x0 = max(350, center - half_width)
    x1 = min(w - 350, center + half_width)
    if x1 - x0 < 60:
        return
    base = world.surface[x0:x1].astype(np.float64).copy()
    profile = base.copy()
    span = x1 - x0
    wind = -1 if rng.integers(2) == 0 else 1

    def add_hill(hx0: int, hx1: int, scale: float) -> None:
        hx0 = max(0, hx0)
        hx1 = min(span - 1, hx1)
        if hx1 - hx0 < 8:
            return
        mid = (hx0 + hx1) // 2
        width = hx1 - hx0
        peak_offset = int(rng.integers(max(1, width // 16), max(2, width // 4 + 1))) * wind
        peak_x = int(np.clip(mid + peak_offset, hx0 + 2, hx1 - 2))
        y_start = float(profile[hx0])
        y_end = float(profile[hx1])
        peak_y = (y_start + y_end) * 0.5 - 35.0 * scale
        xs_left = np.arange(hx0, peak_x + 1, dtype=np.float64)
        t_l = (xs_left - hx0) / max(1.0, float(peak_x - hx0))
        curve_l = y_start + (peak_y - y_start) * (1.0 - (1.0 - t_l) ** 2)
        xs_right = np.arange(peak_x, hx1 + 1, dtype=np.float64)
        t_r = (xs_right - peak_x) / max(1.0, float(hx1 - peak_x))
        curve_r = peak_y + (y_end - peak_y) * (t_r**2)
        profile[hx0 : peak_x + 1] = np.minimum(profile[hx0 : peak_x + 1], curve_l)
        profile[peak_x : hx1 + 1] = np.minimum(profile[peak_x : hx1 + 1], curve_r)

    hill_count = int(rng.integers(8, 11))
    for i in range(hill_count - 1):
        hill_w = int(2.0 / hill_count * span)
        hx = int(i / hill_count * span) + hill_w * 2 // 5 + int(rng.integers(-5, 6))
        frac = i / max(1, hill_count - 2)
        envelope = 1.0 - abs(frac - 0.5) * 2.0
        add_hill(hx - hill_w // 2, hx + hill_w // 2, envelope * 0.32 + 0.18)
    for _ in range(int(rng.integers(1, 3))):
        hill_w = span // 2
        hx = span // 2 + int(rng.integers(-12, 13))
        add_hill(hx - hill_w // 2, hx + hill_w // 2, 0.72)

    # Gentle 5-column moving average guarantees smooth sand slopes without barcode spikes.
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smoothed = np.convolve(np.pad(profile, 2, mode="edge"), kernel, mode="valid")
    top_y = np.clip(np.round(smoothed).astype(np.int16), max(20, int(h * 0.15)), h - 60)
    for idx in range(span):
        col = x0 + idx
        t = int(top_y[idx])
        depth = int(base[idx]) + int(rng.integers(26, 38))
        b = min(h - 1, max(t + 12, depth))
        world.tiles[t:b, col] = Tile.SAND
        world.biomes[t:b, col] = Biome.DESERT
        world.surface[col] = t


def ocean_sand(world, rng):
    """Coastal shelf and descending sand basin; keep sky above sea level as SKY."""
    h, w = world.shape
    for reverse in (False, True):
        coast = int(rng.integers(250, 330))
        edge = w - coast - 1 if reverse else coast
        sea = int(world.surface[edge]) + 8
        floor = float(sea + 80)
        for distance in range(coast):
            x = w - 1 - distance if reverse else distance
            target = sea + 4 + 80 * (1 - distance / coast) ** 0.7
            floor += (target - floor) * 0.12 + rng.uniform(-0.3, 0.3)
            y = int(floor)
            world.tiles[:y, x] = Tile.AIR
            world.tiles[y : min(h, y + 50), x] = Tile.SAND
            world.walls[:y, x] = Wall.NONE
            world.liquid_amount[:sea, x] = 0
            world.liquid_kind[:sea, x] = Liquid.NONE
            world.liquid_amount[sea:y, x] = 255
            world.liquid_kind[sea:y, x] = Liquid.WATER
            world.biomes[:sea, x] = Biome.SKY
            world.biomes[sea : min(h, y + 50), x] = Biome.OCEAN
            world.surface[x] = y


def beaches(world, _rng):
    """Keep late beach touch-up close to the surface, above the rock substrate."""
    h, w = world.shape
    for x in (*range(340), *range(w - 340, w)):
        y = int(world.surface[x])
        patch = world.tiles[y : min(h, y + 50), x]
        patch[np.isin(patch, (Tile.DIRT, Tile.GRASS, Tile.STONE))] = Tile.SAND


def hardmode(world, rng):
    """GERunner origin distribution, inward 3:5 slopes and true converted materials."""
    h, w = world.shape
    fraction = int(rng.integers(300, 400)) * 0.001
    edge_fraction = int(rng.integers(200, 300)) * 0.001
    origins = [int(w * fraction), int(w * (1 - fraction))]
    if world.metadata["dungeon_side"] == "left":
        origins[0] = int(w * edge_fraction)
    else:
        origins[1] = int(w * (1 - edge_fraction))
    good_left = bool(rng.integers(2))
    evil_kind = Biome.CORRUPTION if world.config.evil is Evil.CORRUPTION else Biome.CRIMSON
    evil_lut = _BIOME_CONVERSION_LUTS[evil_kind]
    hallow_lut = _BIOME_CONVERSION_LUTS[Biome.HALLOW]

    # Initial Hardmode V can overwrite existing infection (WorldGen.GERunner).
    extra_overwrite_stone = (Tile.EBONSTONE, Tile.CRIMSTONE, Tile.PEARLSTONE)
    extra_overwrite_grass = (Tile.CORRUPT_GRASS, Tile.CRIMSON_GRASS, Tile.HALLOW_GRASS)
    extra_overwrite_sand = (Tile.EBONSAND, Tile.CRIMSAND, Tile.PEARLSAND)
    extra_overwrite_hsand = (
        Tile.CORRUPT_HARDENED_SAND,
        Tile.CRIMSON_HARDENED_SAND,
        Tile.HALLOW_HARDENED_SAND,
    )
    extra_overwrite_sstone = (
        Tile.CORRUPT_SANDSTONE,
        Tile.CRIMSON_SANDSTONE,
        Tile.HALLOW_SANDSTONE,
    )
    extra_overwrite_ice = (Tile.PURPLE_ICE, Tile.RED_ICE, Tile.PINK_ICE)

    for side, origin in enumerate(origins):
        good = good_left if side == 0 else not good_left
        target_biome = Biome.HALLOW if good else evil_kind
        lut = hallow_lut if good else evil_lut
        radius = int(rng.integers(200, 250)) / 2
        for y in range(h):
            center = origin + (1 if side == 0 else -1) * y * 3 / 5
            left, right = max(0, int(center - radius)), min(w, int(center + radius + 1))
            if left >= right:
                continue
            patch = world.tiles[y, left:right]
            edge = abs(np.arange(left, right) - center) < radius * (
                1 + rng.integers(-10, 11, size=len(patch)) * 0.015
            )
            converted = lut[patch]
            direct = edge & (converted > 0)
            patch[direct] = converted[direct]
            changed = direct.copy()
            # Overwrite previously infected variants during initial Hardmode V.
            for group, base_host in (
                (extra_overwrite_stone, Tile.STONE),
                (extra_overwrite_grass, Tile.GRASS),
                (extra_overwrite_sand, Tile.SAND),
                (extra_overwrite_hsand, Tile.HARDENED_SAND),
                (extra_overwrite_sstone, Tile.SANDSTONE),
                (extra_overwrite_ice, Tile.ICE),
            ):
                m = edge & np.isin(patch, group)
                if np.any(m):
                    patch[m] = lut[int(base_host)]
                    changed |= m
            world.biomes[y, left:right][changed] = target_biome
    world.metadata["hardmode_origins"] = origins
    world.metadata["hardmode"] = True


def runner(world, rng, x, y, strength, steps, wet=False):
    """TileRunner's clipped taper, jittered L1 footprint and bounded velocity."""
    check_cancelled()
    h, w = world.shape
    tiles = world.tiles
    liq_amt = world.liquid_amount
    liq_kind = world.liquid_kind
    water_line = world.metadata["water_line"]
    lava_line = world.metadata["lava_line"]
    vx, vy = float(rng.integers(-10, 11)) * 0.1, float(rng.integers(-10, 11)) * 0.1
    inv_steps = 1.0 / max(1, steps)
    dv = rng.integers(-10, 11, size=(steps, 2)) * 0.05
    for step in range(steps):
        if (step & 63) == 63:
            check_cancelled()
        radius = strength * (1.0 - step * inv_steps) * 0.5
        if radius < 0.5:
            break
        x0 = max(1, int(x - radius))
        x1 = min(w - 1, int(x + radius))
        y0 = max(1, int(y - radius))
        y1 = min(h - 1, int(y + radius))
        if x0 < x1 and y0 < y1:
            patch = tiles[y0:y1, x0:x1]
            yy, xx = np.ogrid[y0:y1, x0:x1]
            jitter = 1.0 + rng.integers(-10, 11, size=patch.shape) * 0.015
            selected = (np.abs(xx - x) + np.abs(yy - y) < strength * 0.5 * jitter) & _RUNNER_HOSTS[
                patch
            ]
            if np.any(selected):
                patch[selected] = Tile.AIR
                if wet:
                    wet_mask = selected & ((yy < water_line) | (yy > lava_line))
                    if np.any(wet_mask):
                        liq_amt[y0:y1, x0:x1][wet_mask] = 255
                        kinds = np.where(yy > lava_line, Liquid.LAVA, Liquid.WATER)
                        liq_kind[y0:y1, x0:x1][wet_mask] = np.broadcast_to(kinds, patch.shape)[
                            wet_mask
                        ]
        x += vx
        y += vy
        vx = max(-1.0, min(1.0, vx + float(dv[step, 0])))
        vy = max(-1.0, min(1.0, vy + float(dv[step, 1])))


def _deposit_runner(
    world,
    rng,
    x: float,
    y: float,
    strength: float,
    steps: int,
    tile: Tile,
    host_lut: np.ndarray,
    *,
    biome_filter: Biome | None = None,
    avoid_wall: Wall | None = None,
) -> None:
    """Terraria 1.4.5.7 TileRunner solid deposit: jagged L1 diamond + tapering velocity drift."""
    check_cancelled()
    h, w = world.shape
    tiles = world.tiles
    biomes = world.biomes
    walls = world.walls
    px, py = float(x), float(y)
    vx = float(rng.integers(-10, 11)) * 0.1
    vy = float(rng.integers(-10, 11)) * 0.1
    speed = math.hypot(vx, vy)
    if speed < 0.45:
        angle = float(rng.uniform(0.0, math.tau))
        vx, vy = math.cos(angle) * 0.72, math.sin(angle) * 0.72
    inv_steps = 1.0 / max(1, steps)
    dv = rng.integers(-10, 11, size=(steps, 2)) * 0.06
    tile_val = int(tile)
    for step in range(steps):
        radius = strength * (1.0 - step * inv_steps) * 0.5
        if radius < 0.45:
            break
        r_pad = int(radius) + 1
        x0 = max(1, int(px) - r_pad)
        x1 = min(w - 1, int(px) + r_pad + 1)
        y0 = max(1, int(py) - r_pad)
        y1 = min(h - 1, int(py) + r_pad + 1)
        if x0 < x1 and y0 < y1:
            patch = tiles[y0:y1, x0:x1]
            yy, xx = np.ogrid[y0:y1, x0:x1]
            jitter = 0.74 + rng.random(patch.shape) * 0.52
            selected = (np.abs(xx - px) + np.abs(yy - py) < radius * jitter) & host_lut[patch]
            if biome_filter is not None:
                selected &= biomes[y0:y1, x0:x1] == biome_filter
            if avoid_wall is not None:
                selected &= walls[y0:y1, x0:x1] != avoid_wall
            if np.any(selected):
                patch[selected] = tile_val
        px += vx
        py += vy
        vx = max(-1.0, min(1.0, vx + float(dv[step, 0])))
        vy = max(-1.0, min(1.0, vy + float(dv[step, 1])))


def _scatter_micro_pockets(
    world,
    rng,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    host_tile: Tile,
    target_tile: Tile,
    seed_prob: float,
    growth_steps: int = 3,
    *,
    biome_filter: Biome | None = None,
    avoid_wall: Wall | None = None,
) -> None:
    """Fast vectorized jagged lenticular micro-pockets matching high-count TileRunner speckles."""
    h, w = world.shape
    y0, y1 = max(1, y0), min(h - 1, y1)
    x0, x1 = max(1, x0), min(w - 1, x1)
    if y1 <= y0 + 2 or x1 <= x0 + 2:
        return
    region = world.tiles[y0:y1, x0:x1]
    eligible = region == host_tile
    if biome_filter is not None:
        eligible &= world.biomes[y0:y1, x0:x1] == biome_filter
    if avoid_wall is not None:
        eligible &= world.walls[y0:y1, x0:x1] != avoid_wall
    if not np.any(eligible):
        return
    pocket = eligible & (rng.random(eligible.shape) < seed_prob)
    for _ in range(growth_steps):
        grow = np.zeros_like(pocket)
        grow[:, 1:] |= pocket[:, :-1] & (rng.random((y1 - y0, x1 - x0 - 1)) < 0.56)
        grow[:, :-1] |= pocket[:, 1:] & (rng.random((y1 - y0, x1 - x0 - 1)) < 0.56)
        grow[1:, :] |= pocket[:-1, :] & (rng.random((y1 - y0 - 1, x1 - x0)) < 0.34)
        grow[:-1, :] |= pocket[1:, :] & (rng.random((y1 - y0 - 1, x1 - x0)) < 0.34)
        pocket |= grow & eligible
    region[pocket] = int(target_tile)


def sand_patches(world, rng):
    """Jagged TileRunner sand pockets in upper dirt/stone (WorldGen.cs SandPatches)."""
    h, w = world.shape
    y_lo = max(20, world.metadata["surface_low"])
    y_hi = min(h - 220, world.layers.rock_layer + 25)
    for _ in range(160):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(340, w - 340)),
            int(rng.integers(y_lo, max(y_lo + 1, y_hi))),
            int(rng.integers(5, 13)),
            int(rng.integers(6, 25)),
            Tile.SAND,
            _DIRT_STONE_HOST,
        )


def rocks_in_dirt(world, rng):
    """RocksInDirt (WorldGen.cs:12347-12376): surface outcrops, seams, and micro-pockets."""
    h, w = world.shape
    y_low = max(15, world.metadata["surface_low"])
    y_high = min(h - 220, world.metadata["surface_high"] + 35)
    y_rock = min(h - 210, world.layers.rock_layer + 25)
    # Surface/shallow rocky outcrops.
    for _ in range(300):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(20, w - 20)),
            int(rng.integers(y_low, max(y_low + 1, y_high))),
            int(rng.integers(5, 15)),
            int(rng.integers(7, 34)),
            Tile.STONE,
            _DIRT_HOST,
        )
    # Mid-band jagged stone veins.
    for _ in range(650):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(20, w - 20)),
            int(rng.integers(y_low, max(y_low + 1, y_rock))),
            int(rng.integers(4, 10)),
            int(rng.integers(5, 26)),
            Tile.STONE,
            _DIRT_HOST,
        )
    # Dense jagged stone speckles across the dirt stratum.
    _scatter_micro_pockets(
        world, rng, y_low, y_rock, 20, w - 20, Tile.DIRT, Tile.STONE, 0.0024, growth_steps=3
    )


def dirt_in_rocks(world, rng):
    """DirtInRocks (WorldGen.cs:12377-12409): deep dirt veins and mottled pockets in Stone."""
    h, w = world.shape
    y_lo = max(20, world.metadata["surface_high"])
    y_hi = min(h - 210, world.layers.underworld - 15)
    for _ in range(750):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(20, w - 20)),
            int(rng.integers(y_lo, max(y_lo + 1, y_hi))),
            int(rng.integers(4, 10)),
            int(rng.integers(6, 30)),
            Tile.DIRT,
            _STONE_HOST,
        )
    _scatter_micro_pockets(
        world, rng, y_lo, y_hi, 20, w - 20, Tile.STONE, Tile.DIRT, 0.0026, growth_steps=3
    )


def clay(world, rng):
    """Clay (WorldGen.cs:12410-12445): meandering terracotta veins in shallow/mid Dirt."""
    h, w = world.shape
    y_lo = max(15, world.metadata["surface_low"])
    y_hi = min(h - 220, world.layers.rock_layer + 10)
    for _ in range(230):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(120, w - 120)),
            int(rng.integers(y_lo, max(y_lo + 1, y_hi))),
            int(rng.integers(5, 13)),
            int(rng.integers(8, 34)),
            Tile.CLAY,
            _DIRT_HOST,
        )
    _scatter_micro_pockets(
        world,
        rng,
        y_lo,
        min(y_hi, world.layers.world_surface + 85),
        120,
        w - 120,
        Tile.DIRT,
        Tile.CLAY,
        0.00045,
        growth_steps=3,
    )


def silt(world, rng):
    """Silt (WorldGen.cs:13659-13699): Cavern silt seams & pockets avoiding Sandstone Desert."""
    h, w = world.shape
    y_lo = world.layers.rock_layer
    y_hi = world.layers.underworld - 20
    for _ in range(260):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(40, w - 40)),
            int(rng.integers(y_lo, max(y_lo + 1, y_hi))),
            int(rng.integers(5, 12)),
            int(rng.integers(10, 34)),
            Tile.SILT,
            _DIRT_STONE_HOST,
            avoid_wall=Wall.SANDSTONE,
        )
    _scatter_micro_pockets(
        world,
        rng,
        y_lo,
        y_hi,
        40,
        w - 40,
        Tile.STONE,
        Tile.SILT,
        0.0005,
        growth_steps=2,
        avoid_wall=Wall.SANDSTONE,
    )


def shinies(world, rng):
    """OresAndShinies (WorldGen.cs:13700-13815): stratified jagged TileRunner ore veins."""
    h, w = world.shape
    selected = tuple(world.metadata["selected_ore_ids"])
    y_surf_lo = max(20, world.metadata["surface_low"])
    y_surf_hi = world.metadata["surface_high"]
    y_rock = world.layers.rock_layer
    y_hell = world.layers.underworld - 12
    specs = (
        (selected[0], 560, y_surf_lo, y_hell, (3, 7), (4, 10), _SHALLOW_ORE_HOST),
        (selected[1], 500, y_surf_hi, y_hell, (3, 7), (4, 10), _SHALLOW_ORE_HOST),
        (selected[2], 420, max(y_surf_hi, y_rock - 30), y_hell, (3, 8), (4, 10), _DEEP_ORE_HOST),
        (selected[3], 340, min(y_hell - 20, y_rock + 20), y_hell, (4, 8), (5, 11), _DEEP_ORE_HOST),
    )
    for tile, count, y0, y1, s_rng, st_rng, host_lut in specs:
        for _ in range(count):
            _deposit_runner(
                world,
                rng,
                int(rng.integers(20, w - 20)),
                int(rng.integers(y0, max(y0 + 1, y1))),
                int(rng.integers(*s_rng)),
                int(rng.integers(*st_rng)),
                tile,
                host_lut,
            )


def slush(world, rng):
    """Slush veins embedded inside Snow/Ice underground caverns."""
    h, w = world.shape
    center = int(world.metadata["snow_x"])
    x0 = max(320, center - 360)
    x1 = min(w - 320, center + 360)
    y0 = max(20, world.layers.world_surface - 15)
    y1 = min(h - 210, world.metadata.get("lava_line", h - 260) - 100)
    if y1 <= y0 + 10 or x1 <= x0 + 20:
        return
    for _ in range(260):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(x0, x1)),
            int(rng.integers(y0, y1)),
            int(rng.integers(5, 13)),
            int(rng.integers(8, 30)),
            Tile.SLUSH,
            _SNOW_ICE_HOST,
            biome_filter=Biome.SNOW,
        )
    _scatter_micro_pockets(
        world,
        rng,
        y0,
        y1,
        x0,
        x1,
        Tile.SNOW,
        Tile.SLUSH,
        0.0014,
        growth_steps=3,
        biome_filter=Biome.SNOW,
    )
    _scatter_micro_pockets(
        world,
        rng,
        y0,
        y1,
        x0,
        x1,
        Tile.ICE,
        Tile.SLUSH,
        0.0014,
        growth_steps=3,
        biome_filter=Biome.SNOW,
    )


def gems(world, rng):
    """Compact crystalline TileRunner gem clusters in Stone and Ice."""
    h, w = world.shape
    y0 = max(40, world.layers.rock_layer - 20)
    y1 = min(h - 210, world.layers.underworld - 18)
    for _ in range(240):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(40, w - 40)),
            int(rng.integers(y0, max(y0 + 1, y1))),
            int(rng.integers(2, 6)),
            int(rng.integers(2, 6)),
            Tile.GEM,
            _GEM_HOST,
        )


def moss(world, rng):
    """MossAndMossCaves (WorldGen.cs:18090-18190): regional cavern moss + 2 glowing Moss Caves."""
    h, w = world.shape
    y0 = world.layers.world_surface + 20
    y1 = world.layers.underworld - 25
    if y1 <= y0 + 20:
        return

    # 1. Three horizontal regional moss color zones on exposed cavern Stone walls.
    chosen_moss = [
        _MOSS_VARIANTS[int(idx)] for idx in rng.choice(len(_MOSS_VARIANTS), size=3, replace=False)
    ]
    sub_tiles = world.tiles[y0:y1, :]
    sub_biomes = world.biomes[y0:y1, :]
    air = sub_tiles == Tile.AIR
    adj1 = (
        np.roll(air, 1, axis=0)
        | np.roll(air, -1, axis=0)
        | np.roll(air, 1, axis=1)
        | np.roll(air, -1, axis=1)
    )
    adj2 = (
        adj1
        | np.roll(adj1, 1, axis=0)
        | np.roll(adj1, -1, axis=0)
        | np.roll(adj1, 1, axis=1)
        | np.roll(adj1, -1, axis=1)
    )
    exposed_stone = (sub_tiles == Tile.STONE) & adj2 & (sub_biomes == Biome.FOREST)
    band_edges = (340, w // 3, (2 * w) // 3, w - 340)
    for band_idx, moss_tile in enumerate(chosen_moss):
        bx0, bx1 = band_edges[band_idx], band_edges[band_idx + 1]
        for _ in range(55):
            cx = int(rng.integers(bx0 + 20, max(bx0 + 21, bx1 - 20)))
            cy = int(rng.integers(20, max(21, (y1 - y0) - 20)))
            rx = int(rng.integers(14, 28))
            ry = int(rng.integers(9, 18))
            px0, px1 = max(2, cx - rx), min(w - 2, cx + rx + 1)
            py0, py1 = max(1, cy - ry), min(y1 - y0 - 1, cy + ry + 1)
            yy, xx = np.ogrid[py0:py1, px0:px1]
            patch_mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= (
                0.85 + rng.random((py1 - py0, px1 - px0)) * 0.30
            )
            apply = patch_mask & exposed_stone[py0:py1, px0:px1]
            if np.any(apply):
                sub_tiles[py0:py1, px0:px1][apply] = int(moss_tile)

    # 2. Two Glowing Neon Moss Caves avoiding center 0.38W..0.62W and major structures.
    glow_target = max(1, w // 2100)
    placed = 0
    center_lo, center_hi = round(w * 0.38), round(w * 0.62)
    for _ in range(glow_target * 25):
        if placed >= glow_target:
            break
        side_left = (placed % 2) == 0
        cx = (
            int(rng.integers(380, center_lo))
            if side_left
            else int(rng.integers(center_hi, w - 380))
        )
        cy = int(rng.integers(world.layers.rock_layer + 25, world.layers.underworld - 55))
        if world.biomes[cy, cx] != Biome.FOREST:
            continue
        if not _can_place(world, cx - 34, cy - 22, 68, 44, padding=8):
            continue
        cavern = np.zeros((56, 76), dtype=bool)
        ox, oy = cx - 38, cy - 28
        if ox < 4 or oy < world.layers.world_surface + 15 or ox + 76 >= w - 4 or oy + 56 >= h - 210:
            continue
        px, py = 38.0, 28.0
        for _ in range(int(rng.integers(3, 6))):
            rx, ry = int(rng.integers(10, 18)), int(rng.integers(7, 13))
            yy, xx = np.ogrid[:56, :76]
            dist = ((xx - px) / rx) ** 2 + ((yy - py) / ry) ** 2
            cavern |= dist + rng.random(dist.shape) * 0.22 <= 1.0
            px = float(np.clip(px + rng.integers(-11, 12), 16, 60))
            py = float(np.clip(py + rng.integers(-6, 7), 14, 42))
        local = world.tiles[oy : oy + 56, ox : ox + 76]
        can_carve = _CARVABLE_SMALL[local] | (local == Tile.AIR)
        local[cavern & can_carve] = Tile.AIR
        world.walls[oy : oy + 56, ox : ox + 76][cavern] = Wall.STONE
        world.liquid_amount[oy : oy + 56, ox : ox + 76][cavern] = 0
        world.liquid_kind[oy : oy + 56, ox : ox + 76][cavern] = Liquid.NONE
        # Coat 2-tile rock crust around the newly carved cavern with glowing moss.
        l_air = local == Tile.AIR
        ring1 = (
            np.roll(l_air, 1, axis=0)
            | np.roll(l_air, -1, axis=0)
            | np.roll(l_air, 1, axis=1)
            | np.roll(l_air, -1, axis=1)
        )
        ring2 = (
            ring1
            | np.roll(ring1, 1, axis=0)
            | np.roll(ring1, -1, axis=0)
            | np.roll(ring1, 1, axis=1)
            | np.roll(ring1, -1, axis=1)
        )
        rim = ring2 & ~l_air & np.isin(local, (Tile.STONE, Tile.DIRT, *_MOSS_VARIANTS))
        local[rim] = Tile.MOSS_GLOW
        ys, xs = np.nonzero(cavern | rim)
        if len(xs):
            _add_clipped_marker(
                world,
                "Moss cave",
                ox + int(xs.min()),
                oy + int(ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
                "❖",
            )
            placed += 1
    world.metadata["moss_cave_count"] = placed


def small_holes(world, rng):
    h, w = world.shape
    for _ in range(int(w * h * 0.0015 * 0.6)):
        wet = rng.integers(5) == 0
        for strength, steps in (((2, 5), (2, 20)), ((8, 15), (7, 30))):
            runner(
                world,
                rng,
                int(rng.integers(1, w - 1)),
                int(rng.integers(world.metadata["surface_high"], h - 1)),
                int(rng.integers(*strength)),
                int(rng.integers(*steps)),
                wet,
            )


def dirt_caves(world, rng):
    h, w = world.shape
    for _ in range(int(w * h * 0.00003)):
        x = int(rng.integers(350, w - 350))
        y = int(rng.integers(world.metadata["surface_low"], world.metadata["rock_high"] + 1))
        if abs(x - w // 2) < w * 0.05 and y < world.layers.world_surface:
            continue
        runner(
            world,
            rng,
            x,
            y,
            int(rng.integers(5, 15)),
            int(rng.integers(30, 200)),
            rng.integers(6) == 0,
        )


def rock_caves(world, rng):
    h, w = world.shape
    for _ in range(int(w * h * 0.00013 * 0.6)):
        runner(
            world,
            rng,
            int(rng.integers(1, w - 1)),
            int(rng.integers(world.metadata["rock_high"], h - 1)),
            int(rng.integers(6, 20)),
            int(rng.integers(50, 300)),
            rng.integers(10) == 0,
        )


def ice_biome(world, rng):
    center = world.metadata["snow_x"]
    left, right = center - int(rng.integers(200, 300)), center + int(rng.integers(200, 300))
    bottom = world.metadata["lava_line"] - 140
    for y in range(bottom):
        drift = -1 if world.metadata["dungeon_side"] == "left" else 1
        left += int(rng.integers(-4, 4) / 2) + (drift if rng.integers(4) == 0 else 0)
        right += int(rng.integers(-3, 5) / 2) + (drift if rng.integers(4) == 0 else 0)
        x0, x1 = max(320, left), min(world.shape[1] - 320, right)
        patch = world.tiles[y, x0:x1]
        patch[np.isin(patch, (Tile.DIRT, Tile.GRASS, Tile.SAND, Tile.CLAY))] = Tile.SNOW
        patch[patch == Tile.STONE] = Tile.ICE
        world.biomes[y, x0:x1][y >= world.surface[x0:x1]] = Biome.SNOW


def jungle(world, rng):
    """Overlapping deep mud masses and an upward mud runner to the surface."""
    h, w = world.shape
    origin = int(world.metadata["jungle_x"])
    center_y = (h + world.layers.rock_layer) // 2
    mask = np.zeros(world.shape, bool)
    centers = [
        (
            origin + int(rng.integers(-150, 151)),
            center_y + int(rng.integers(-100, 101)),
            int(rng.integers(375, 750)),
        )
        for _ in range(3)
    ]
    x = float(np.mean([p[0] for p in centers]))
    for y in range(center_y, 100, -12):
        x = float(np.clip(x + rng.integers(-12, 13), origin - 120, origin + 120))
        centers.append((int(x), y, int(rng.integers(600, 900))))
    for x, y, strength in centers:
        radius = strength // 2
        x0, x1 = max(350, x - radius), min(w - 350, x + radius)
        y0, y1 = max(0, y - radius), min(h - 200, y + radius)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] |= abs(xx - x) + abs(yy - y) < radius
    yy = np.arange(h)[:, None]
    mask &= yy >= world.surface
    hosts = np.isin(world.tiles, (Tile.DIRT, Tile.STONE, Tile.GRASS, Tile.CLAY, Tile.SILT))
    world.tiles[mask & hosts] = Tile.MUD
    world.biomes[mask] = Biome.JUNGLE
    world.walls[mask & (world.walls != Wall.NONE)] = Wall.JUNGLE


def _desert_clusters(blocks, rng):
    """Depth-two discovery and neighboring cluster claim/remove competition."""
    rows, columns = blocks.shape
    groups = []
    labels = np.full(blocks.shape, -1, dtype=int)
    for x in range(columns):
        for y in range(rows):
            if not blocks[y, x] or rng.integers(2):
                continue
            found, stack = [], [(x, y, 2)]
            while stack:
                px, py, depth = stack.pop()
                if not (0 <= px < columns and 0 <= py < rows) or not blocks[py, px]:
                    continue
                blocks[py, px] = False
                found.append((px, py))
                if depth:
                    stack.extend(
                        (px + dx, py + dy, depth - 1)
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    )
            if len(found) > 2:
                index = len(groups)
                groups.append(found)
                for px, py in found:
                    labels[py, px] = index
    for group in groups:
        for x, y in group:
            current = labels[y, x]
            if current < 0:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                px, py = x + dx, y + dy
                if 0 <= px < columns and 0 <= py < rows:
                    other = labels[py, px]
                    if other >= 0 and other != current:
                        labels[labels == other] = -1 if rng.integers(2) == 0 else current
    return [
        np.flatnonzero(labels == index)
        for index in np.unique(labels)
        if index >= 0 and np.count_nonzero(labels == index) >= 4
    ]


def full_desert(world, rng):
    """Vectorized DesertHive cluster potential field (DesertHive.cs:46-70)."""
    h, w = world.shape
    columns, rows = 80, int((rng.random() * 0.5 + 1.5) * 170)
    width, depth = columns * 4, rows * 2
    x0 = int(np.clip(world.metadata["desert_x"] - width // 2, 350, w - 350 - width))
    terrain_slice = world.surface[x0 : x0 + width]
    y0 = int((terrain_slice.mean() + terrain_slice.max()) / 2) + int(rng.integers(40, 60))
    depth = min(depth, h - 220 - y0)
    rows = depth // 2
    by, bx = np.ogrid[:rows, :columns]
    domain = ((bx - columns / 2) / (columns / 2)) ** 2 + (
        (by - rows / 2) / (rows / 2)
    ) ** 2 < 0.8**2
    blocks = (rng.random((rows, columns)) < 0.5) & domain
    clusters = _desert_clusters(blocks, rng)
    first = np.zeros((depth, width), dtype=np.float32)
    second = np.zeros((depth, width), dtype=np.float32)
    for cluster in clusters:
        cy, cx = np.divmod(cluster, columns)
        if len(cx) < 2:
            continue
        lx, rx = max(0, int(cx.min()) - 10) * 4, min(columns, int(cx.max()) + 11) * 4
        ty, by_end = max(0, int(cy.min()) - 10) * 2, min(rows, int(cy.max()) + 11) * 2
        pxs = cx.astype(np.float32) + rng.uniform(-0.25, 0.25, size=len(cx)).astype(np.float32)
        pys = cy.astype(np.float32) + rng.uniform(-0.25, 0.25, size=len(cy)).astype(np.float32)
        xs = np.arange(lx, rx, dtype=np.float32) * 0.25
        ys = np.arange(ty, by_end, dtype=np.float32) * 0.5
        dx2 = (xs[None, :] - pxs[:, None]) ** 2  # (K, W)
        dy2 = (ys[None, :] - pys[:, None]) ** 2  # (K, H)
        potential = np.zeros((by_end - ty, rx - lx), dtype=np.float32)
        for k in range(len(pxs)):
            potential += 1.0 / np.maximum(0.01, dy2[k, :, None] + dx2[k, None, :])
        a, b = first[ty:by_end, lx:rx], second[ty:by_end, lx:rx]
        b[:] = np.maximum(b, np.minimum(a, potential))
        a[:] = np.maximum(a, potential)
    total = first + second
    region = world.tiles[y0 : y0 + depth, x0 : x0 + width]
    region[total > 0.7] = Tile.HARDENED_SAND
    region[total > 1.8] = Tile.SANDSTONE
    region[total > 3.5] = Tile.AIR
    selected = total > 0.7
    world.biomes[y0 : y0 + depth, x0 : x0 + width][selected] = Biome.DESERT
    world.walls[y0 : y0 + depth, x0 : x0 + width][selected] = Wall.SANDSTONE
    world.liquid_amount[y0 : y0 + depth, x0 : x0 + width][selected] = 0
    world.liquid_kind[y0 : y0 + depth, x0 : x0 + width][selected] = Liquid.NONE
    for x in range(x0, x0 + width):
        top = int(world.surface[x])
        world.tiles[top : y0 + 15, x][
            np.isin(world.tiles[top : y0 + 15, x], (Tile.DIRT, Tile.STONE, Tile.GRASS, Tile.CLAY))
        ] = Tile.SAND
        world.biomes[top : y0 + 15, x] = Biome.DESERT
    world.metadata["underground_desert_bounds"] = [x0, y0, x0 + width, y0 + depth]


def floating_islands(world, rng):
    """Drifting Cloud Island + Cloud Lake pass (WorldGen.cs:13443-13605, 81340-81496)."""
    h, w = world.shape
    normal_count = max(2, int(w * 0.0008))  # 3 on Small (4200)
    sky_lakes = 1
    total = normal_count + sky_lakes
    placed_xs: list[int] = []
    surface_low = int(world.metadata.get("surface_low", int(world.surface.min())))
    sky_max_y = max(96, min(world.layers.world_surface - 95, surface_low - 50))
    sky_min_y = max(62, min(90, sky_max_y - 25))
    island_records: list[dict[str, int | bool]] = []

    for index in range(total):
        is_lake = index >= normal_count
        chosen_x = None
        for _ in range(300):
            cand = int(rng.integers(round(w * 0.10), round(w * 0.90)))
            if abs(cand - w // 2) < 150:
                continue
            if any(abs(cand - px) < 180 for px in placed_xs):
                continue
            chosen_x = cand
            break
        if chosen_x is None:
            continue
        placed_xs.append(chosen_x)
        cy = int(rng.integers(sky_min_y, max(sky_min_y + 1, sky_max_y)))

        # Drifting cloud runner (WorldGen.FloatingIsland:81340-81496)
        size = float(rng.integers(82, 118))
        steps = int(rng.integers(19, 25))
        px, py = float(chosen_x), float(cy)
        vx = float(rng.integers(-20, 21)) * 0.2
        while -1.6 < vx < 1.6:
            vx = float(rng.integers(-20, 21)) * 0.2
        vy = float(rng.integers(-20, -10)) * 0.02

        cloud_mask = np.zeros(world.shape, dtype=bool)
        soil_mask = np.zeros(world.shape, dtype=bool)
        rain_mask = np.zeros(world.shape, dtype=bool)

        for step in range(steps):
            if size <= 10:
                break
            r_eff = size * float(rng.integers(82, 118)) * 0.01 * 0.42
            x0, x1 = max(2, int(px - r_eff - 2)), min(w - 2, int(px + r_eff + 3))
            y0, y1 = max(2, int(py - r_eff * 0.5 - 2)), min(h - 2, int(py + r_eff * 0.6 + 3))
            if x0 < x1 and y0 < y1:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                # Flat-ish undulating surface line along the island top.
                top_line = py + np.sin((xx - chosen_x) * 0.14) * 1.4
                dist = np.sqrt((xx - px) ** 2 + ((yy - py) * 2.0) ** 2)
                body = (yy >= top_line) & (dist < r_eff)
                cloud_mask[y0:y1, x0:x1] |= body
                # Upper core becomes Dirt (or basin for Cloud Lake); deep bottom becomes Rain Cloud.
                soil_depth = py + r_eff * (0.28 if is_lake else 0.34)
                soil_mask[y0:y1, x0:x1] |= (
                    body & (yy <= soil_depth) & (dist < r_eff * (0.76 if is_lake else 0.80))
                )
                rain_mask[y0:y1, x0:x1] |= body & (yy > py + r_eff * 0.32) & (dist < r_eff * 0.92)
            size -= float(rng.integers(0, 4))
            px += vx
            py += vy
            vx = float(np.clip(vx + rng.integers(-10, 11) * 0.05, -1.0, 1.0))
            vy = float(np.clip(vy + rng.integers(-10, 11) * 0.05, -0.2, 0.2))

        if not np.any(cloud_mask):
            continue

        # Paint cloud base, rain cloud belly, and dirt/water cap.
        world.tiles[cloud_mask] = Tile.CLOUD
        world.tiles[rain_mask] = Tile.RAIN_CLOUD
        world.walls[cloud_mask & ~soil_mask] = Wall.CLOUD
        world.tiles[soil_mask] = Tile.DIRT
        world.walls[soil_mask] = Wall.DIRT

        ys, xs = np.nonzero(cloud_mask)
        ix0, ix1 = int(xs.min()), int(xs.max())
        iy0, iy1 = int(ys.min()), int(ys.max())
        icx = (ix0 + ix1) // 2

        if is_lake:
            # Carve a natural water bowl into the center of the Cloud Lake.
            bowl_rx = max(14, (ix1 - ix0) // 3)
            bowl_ry = max(7, (iy1 - iy0) // 2)
            by0, by1 = max(2, iy0), min(h - 2, iy0 + bowl_ry + 2)
            bx0, bx1 = max(2, icx - bowl_rx), min(w - 2, icx + bowl_rx + 1)
            yy, xx = np.ogrid[by0:by1, bx0:bx1]
            bowl = ((xx - icx) / bowl_rx) ** 2 + ((yy - iy0) / bowl_ry) ** 2 <= 1.0
            world.tiles[by0:by1, bx0:bx1][bowl] = Tile.AIR
            world.walls[by0:by1, bx0:bx1][bowl] = Wall.NONE
            water = bowl & (yy >= iy0 + 2)
            world.liquid_kind[by0:by1, bx0:bx1][water] = Liquid.WATER
            world.liquid_amount[by0:by1, bx0:bx1][water] = 255
            # Grass on flanking rim dirt.
            local = world.tiles[max(1, iy0 - 1) : iy1 + 1, ix0 : ix1 + 1]
            air_above = np.zeros_like(local, dtype=bool)
            air_above[1:] = local[:-1] == Tile.AIR
            local[(local == Tile.DIRT) & air_above] = Tile.GRASS
            _add_clipped_marker(world, "Floating lake", ix0, iy0, ix1 - ix0 + 1, iy1 - iy0 + 1, "≈")
            island_records.append({"x": icx, "y": iy0, "width": ix1 - ix0 + 1, "is_lake": True})
        else:
            # Exposed Dirt top grows Forest Grass.
            local = world.tiles[max(1, iy0 - 1) : iy1 + 1, ix0 : ix1 + 1]
            air_above = np.zeros_like(local, dtype=bool)
            air_above[1:] = local[:-1] == Tile.AIR
            local[(local == Tile.DIRT) & air_above] = Tile.GRASS
            _add_clipped_marker(
                world, "Floating island", ix0, iy0, ix1 - ix0 + 1, iy1 - iy0 + 1, "◇"
            )
            island_records.append({"x": icx, "y": iy0, "width": ix1 - ix0 + 1, "is_lake": False})

    world.metadata["floating_islands"] = island_records


def mushroom_patches(world, rng):
    """Terraced Glowing Mushroom caverns (WorldGen.ShroomPatch:82396-82542)."""
    h, w = world.shape
    count = int(rng.integers(4, 7))
    placed = 0
    for _ in range(count * 8):
        if placed >= count:
            break
        cx = int(rng.integers(450, w - 450))
        cy = int(rng.integers(world.layers.rock_layer + 40, world.layers.underworld - 80))
        if not _can_place(world, cx - 55, cy - 28, 110, 56, padding=6):
            continue
        size = float(rng.integers(80, 102))
        steps = int(rng.integers(18, 25))
        px, py = float(cx), float(cy) - steps * 0.3
        vx = float(rng.integers(-100, 101)) * 0.005
        vy = float(rng.integers(-200, -100)) * 0.005

        mud_mask = np.zeros(world.shape, dtype=bool)
        air_mask = np.zeros(world.shape, dtype=bool)

        for step in range(steps):
            if size <= 12:
                break
            r_eff = size * float(rng.integers(82, 118)) * 0.01
            rx = int(r_eff * 0.45) + 2
            ry = int(r_eff * 0.22) + 2
            x0, x1 = max(2, int(px - rx)), min(w - 2, int(px + rx + 1))
            y0, y1 = max(2, int(py - ry)), min(h - 2, int(py + ry + 1))
            if x0 < x1 and y0 < y1:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                dist = np.sqrt((xx - px) ** 2 + ((yy - py) * 2.3) ** 2)
                jitter = 0.94 + rng.random(dist.shape) * 0.12
                outer = dist < r_eff * 0.40 * jitter
                dome = (dist < r_eff * 0.22) & (yy < py + 1)
                mud_mask[y0:y1, x0:x1] |= outer
                air_mask[y0:y1, x0:x1] |= dome
            size -= float(rng.integers(0, 3))
            px += vx * 2.0
            py += vy
            vx = float(np.clip(vx + rng.integers(-100, 110) * 0.005, -0.5, 0.5))
            if -0.5 < vx < 0.5:
                vx = -0.5 if vx < 0 else 0.5
            vy = float(np.clip(vy - rng.integers(0, 110) * 0.005, -0.5, 0.5))

            # Hanging mud shelves/pillars inside cavern (WorldGen.ShroomPatch tendrils).
            if step % 3 == 0:
                tx = int(np.clip(px + rng.integers(-22, 23), 10, w - 10))
                ty = int(np.clip(py + rng.integers(2, 16), 10, h - 220))
                srx, sry = int(rng.integers(5, 11)), int(rng.integers(2, 5))
                sx0, sx1 = max(2, tx - srx), min(w - 2, tx + srx + 1)
                sy0, sy1 = max(2, ty - sry), min(h - 2, ty + sry + 1)
                yy, xx = np.ogrid[sy0:sy1, sx0:sx1]
                shelf = ((xx - tx) / srx) ** 2 + ((yy - ty) / sry) ** 2 <= 1.0
                mud_mask[sy0:sy1, sx0:sx1] |= shelf
                air_mask[sy0:sy1, sx0:sx1] &= ~shelf

        if not np.any(mud_mask):
            continue
        ys, xs = np.nonzero(mud_mask | air_mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        region_tiles = world.tiles[y0:y1, x0:x1]
        local_mud = mud_mask[y0:y1, x0:x1]
        local_air = air_mask[y0:y1, x0:x1]
        can_edit = _CARVABLE_SMALL[region_tiles] | (region_tiles == Tile.AIR)
        region_tiles[local_mud & can_edit] = Tile.MUD
        region_tiles[local_air & can_edit] = Tile.AIR
        world.walls[y0:y1, x0:x1][local_mud | local_air] = Wall.MUSHROOM
        world.biomes[y0:y1, x0:x1][local_mud | local_air] = Biome.MUSHROOM
        # Clear lava in mushroom cave.
        lava = world.liquid_kind[y0:y1, x0:x1] == Liquid.LAVA
        world.liquid_amount[y0:y1, x0:x1][lava & (local_mud | local_air)] = 0
        world.liquid_kind[y0:y1, x0:x1][lava & (local_mud | local_air)] = Liquid.NONE

        # Grow Mushroom Grass on exposed Mud surfaces + Giant Glowing Mushrooms!
        air = region_tiles == Tile.AIR
        exposed = (region_tiles == Tile.MUD) & (
            np.roll(air, 1, axis=0)
            | np.roll(air, -1, axis=0)
            | np.roll(air, 1, axis=1)
            | np.roll(air, -1, axis=1)
        )
        exposed[0] = exposed[-1] = exposed[:, 0] = exposed[:, -1] = False
        region_tiles[exposed] = Tile.MUSHROOM_GRASS
        # Place giant glowing mushroom caps on floor strips with overhead clearance.
        floor_y, floor_x = np.nonzero(
            (region_tiles == Tile.MUSHROOM_GRASS) & np.roll(air, 1, axis=0)
        )
        for idx in range(0, len(floor_x), 7):
            fy, fx = int(floor_y[idx]), int(floor_x[idx])
            mh = int(rng.integers(4, 9))
            if fy - mh < 2 or fx < 3 or fx >= (x1 - x0) - 3:
                continue
            if np.all(region_tiles[fy - mh : fy, fx] == Tile.AIR):
                region_tiles[fy - mh : fy, fx] = Tile.GIANT_MUSHROOM
                cap_w = int(rng.integers(2, 4))
                cap = region_tiles[fy - mh : fy - mh + 2, fx - cap_w : fx + cap_w + 1]
                cap[cap == Tile.AIR] = Tile.GIANT_MUSHROOM

        _add_clipped_marker(world, "Glowing mushroom", x0, y0, x1 - x0, y1 - y0, "G")
        placed += 1


def _organic_stone_biome(world, rng, tile: Tile, kind: str, *, stepped: bool):
    """Organic jagged Granite or stratified Marble caverns instead of ellipses."""
    h, w = world.shape
    count = int(rng.integers(4, 7))
    placed = 0
    for _ in range(count * 8):
        if placed >= count:
            break
        cx = int(rng.integers(420, w - 420))
        cy = int(rng.integers(world.layers.rock_layer + 35, world.layers.underworld - 75))
        if not _can_place(world, cx - 55, cy - 30, 110, 60, padding=5):
            continue
        outer = np.zeros(world.shape, dtype=bool)
        inner = np.zeros(world.shape, dtype=bool)
        lobes = int(rng.integers(4, 8))
        px, py = float(cx), float(cy)
        for _ in range(lobes):
            rx = int(rng.integers(18, 34)) if not stepped else int(rng.integers(14, 26))
            ry = int(rng.integers(7, 13)) if not stepped else int(rng.integers(9, 18))
            x0, x1 = max(2, int(px - rx - 6)), min(w - 2, int(px + rx + 7))
            y0, y1 = max(2, int(py - ry - 5)), min(h - 2, int(py + ry + 6))
            yy, xx = np.ogrid[y0:y1, x0:x1]
            if stepped:
                # Angular stepped granite ledges (L1 + quantized noise).
                dist = (np.abs(xx - px) / rx) * 0.85 + (np.abs(yy - py) / ry) * 0.85
                jitter = (rng.random(dist.shape) - 0.5) * 0.16
                outer[y0:y1, x0:x1] |= dist + jitter < 1.25
                inner[y0:y1, x0:x1] |= dist + jitter < 0.82
            else:
                # Wide undulating stratified marble caves.
                wave = np.sin((xx - cx) * 0.12) * 2.2
                dist = ((xx - px) / rx) ** 2 + ((yy - py - wave) / ry) ** 2
                outer[y0:y1, x0:x1] |= dist < 1.30
                inner[y0:y1, x0:x1] |= dist < 0.78
            px += float(rng.integers(-22, 23))
            py += float(rng.integers(-8, 9))

        ys, xs = np.nonzero(outer)
        if not len(xs):
            continue
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        region = world.tiles[y0:y1, x0:x1]
        can_edit = _CARVABLE_SMALL[region] | (region == Tile.AIR)
        region[outer[y0:y1, x0:x1] & can_edit] = tile
        region[inner[y0:y1, x0:x1] & can_edit] = Tile.AIR
        world.walls[y0:y1, x0:x1][outer[y0:y1, x0:x1]] = Wall.STONE
        _add_clipped_marker(world, kind, x0, y0, x1 - x0, y1 - y0, "S")
        placed += 1


def granite(world, rng):
    _organic_stone_biome(world, rng, Tile.GRANITE, "Granite biome", stepped=True)


def marble(world, rng):
    _organic_stone_biome(world, rng, Tile.MARBLE, "Marble biome", stepped=False)


def evil_biome(world, rng):
    """Surface conversion plus ChasmRunner/CrimStart connected scars using exact tile variants."""
    h, w = world.shape
    candidates = [
        x
        for x in range(450, w - 450, 25)
        if abs(x - w // 2) > 500
        and abs(x - world.metadata["jungle_x"]) > 500
        and abs(x - world.metadata["snow_x"]) > 350
    ]
    center = candidates[int(rng.integers(len(candidates)))]
    world.metadata["evil_x"] = center
    crimson = world.config.evil is Evil.CRIMSON
    biome = Biome.CRIMSON if crimson else Biome.CORRUPTION
    stone = Tile.CRIMSTONE if crimson else Tile.EBONSTONE
    grass = Tile.CRIMSON_GRASS if crimson else Tile.CORRUPT_GRASS
    lut = _BIOME_CONVERSION_LUTS[biome]

    outer = np.zeros(world.shape, bool)
    inner = np.zeros(world.shape, bool)
    scar_shell = np.zeros(world.shape, bool)

    def stamp(x, y, radius, shell=12):
        x0, x1 = max(1, int(x - radius - shell)), min(w - 1, int(x + radius + shell) + 1)
        y0, y1 = max(1, int(y - radius - shell)), min(h - 1, int(y + radius + shell) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        distance = abs(xx - x) + abs(yy - y)
        outer[y0:y1, x0:x1] |= distance < radius + shell
        scar_shell[y0:y1, x0:x1] |= distance < radius + shell
        inner[y0:y1, x0:x1] |= distance < radius

    for x in range(max(350, center - 240), min(w - 350, center + 240)):
        y = int(world.surface[x])
        outer[max(0, y - 1) : y + int(rng.integers(18, 45)), x] = True

    for origin in (center - 70, center + 80):
        x, y = float(origin), float(world.surface[origin] - 1)
        vx, vy = float(rng.uniform(-1, 1)), float(rng.uniform(0.5, 2.5))
        target = world.layers.world_surface + (100 if crimson else 45)
        radius = float(rng.integers(7, 12))
        for _ in range(700):
            radius = float(np.clip(radius + rng.integers(-1, 2), 7, 12 if crimson else 10))
            stamp(x, y, radius, 15)
            if y >= target:
                break
            vx = float(np.clip(vx + rng.uniform(-0.3, 0.3), -1.5, 1.5))
            vx += 0.1 if x < origin - 50 else -0.1 if x > origin + 50 else 0
            vy = float(np.clip(vy + rng.uniform(-0.2, 0.2), 0.5, 2))
            x, y = x + vx, y + vy
        if crimson:
            for _ in range(50):
                stamp(x + rng.integers(-20, 21), y + rng.integers(-20, 21), rng.integers(10, 14), 8)
            for direction in (-1, 1):
                for finger in range(3):
                    px, py = x, y
                    for _ in range(int(rng.integers(35, 70))):
                        stamp(px, py, 4, 9)
                        px += direction
                        py += (finger - 1) * 0.45 + rng.uniform(-0.15, 0.15)
        else:
            for direction in (-1, 1):
                px, py = x, y
                for _ in range(int(rng.integers(20, 40))):
                    stamp(px, py, 5, 14)
                    px += direction * 1.3
                    py += rng.uniform(-0.5, 0.5)

    # Convert Stone/Sand/Sandstone/Hardened Sand/Ice/Grass to their true infected types.
    # Only the chasm/cavern shell itself becomes Ebonstone/Crimstone; surface Dirt stays
    # Dirt with Corrupt/Crimson Grass on top (never solid Ebonstone dirt).
    converted = lut[world.tiles]
    convert_mask = outer & (converted > 0)
    world.tiles[convert_mask] = converted[convert_mask]
    # Chasm/cavern walls explicitly build an Ebonstone/Crimstone rock shell (as in ChasmRunner).
    shell_dirt = scar_shell & (world.tiles == Tile.DIRT)
    world.tiles[shell_dirt] = stone
    # Exposed Dirt on surface of evil biome grows Corrupt/Crimson Grass.
    air_above = np.zeros(world.shape, dtype=bool)
    air_above[1:] = world.tiles[:-1] == Tile.AIR
    surf_dirt = outer & (world.tiles == Tile.DIRT) & air_above
    world.tiles[surf_dirt] = grass

    world.tiles[
        inner
        & (_CARVABLE_SMALL[world.tiles] | np.isin(world.tiles, CORRUPTION_TILES + CRIMSON_TILES))
    ] = Tile.AIR
    world.walls[inner] = Wall.STONE
    world.biomes[outer] = biome
    world.liquid_amount[outer], world.liquid_kind[outer] = 0, Liquid.NONE
    world.metadata["evil_initial_depth"] = int(np.nonzero(outer)[0].max()) + 1


def underworld(world, rng):
    """Source-backed Underworld: undulating Ash ceiling, lava basins, ash islands & HellForts.

    Source: WorldGen.cs:14164-14300 (Underworld) and 33758-34165 (HellFort).
    """
    h, w = world.shape
    uw_top = world.layers.underworld  # h - 200
    top = h - int(rng.integers(165, 188))
    lava_line = h - int(rng.integers(58, 72))
    world.metadata["underworld_lava_level"] = lava_line

    ceilings = np.empty(w, dtype=np.int16)
    floors = np.empty(w, dtype=np.int16)
    floor = h - int(rng.integers(58, 78))
    for x in range(w):
        top = int(np.clip(top + rng.integers(-3, 4), h - 188, h - 155))
        ceilings[x] = top
        floor = int(np.clip(floor + rng.integers(-6, 7), h - 98, h - 46))
        floors[x] = floor

    # Smooth floor slightly for organic undulating ash basins.
    kernel = np.ones(9, dtype=np.float64) / 9.0
    floors = np.round(
        np.convolve(np.pad(floors.astype(np.float64), 4, mode="edge"), kernel, mode="valid")
    ).astype(np.int16)

    yy = np.arange(h)[:, None]
    # 1. Undulating Ash ceiling band [ceilings - 28, ceilings) preserves existing cavern tunnels.
    ash_roof = (
        (yy >= (ceilings[None, :] - 28)) & (yy < ceilings[None, :]) & (world.tiles != Tile.AIR)
    )
    world.tiles[ash_roof] = Tile.ASH
    world.biomes[yy >= (ceilings[None, :] - 28)] = Biome.UNDERWORLD

    # 2. Carve the vast Underworld cavern below the undulating ceiling.
    open_cavern = yy >= ceilings[None, :]
    world.tiles[open_cavern] = Tile.AIR
    world.walls[open_cavern] = Wall.NONE
    world.liquid_amount[open_cavern] = 0
    world.liquid_kind[open_cavern] = Liquid.NONE

    # 3. Build organic Ash floor islands and hanging stalactite ridges.
    world.tiles[yy >= floors[None, :]] = Tile.ASH

    # Hanging Ash stalactites from the undulating ceiling (WorldGen.cs:14228-14245).
    for _ in range(115):
        sx = int(rng.integers(20, w - 20))
        sy = int(ceilings[sx]) - 2
        length = int(rng.integers(18, 48))
        half_w = float(rng.integers(6, 15))
        for dy in range(length):
            ry = sy + dy
            if ry >= h - 45:
                break
            cur_w = max(1, int(half_w * (1.0 - dy / length) + rng.integers(-1, 2)))
            sx = int(np.clip(sx + rng.integers(-1, 2), cur_w + 1, w - cur_w - 2))
            world.tiles[ry, sx - cur_w : sx + cur_w + 1] = Tile.ASH

    # Ash bridge islands & lava-carved pockets along the lower sea (WorldGen.cs:14248-14295).
    for _ in range(105):
        ix = int(rng.integers(30, w - 30))
        iy = int(rng.integers(h - 112, h - 50))
        rx = int(rng.integers(18, 48))
        ry = int(rng.integers(8, 20))
        x0, x1 = max(2, ix - rx), min(w - 2, ix + rx + 1)
        y0, y1 = max(uw_top + 10, iy - ry), min(h - 3, iy + ry + 1)
        ly, lx = np.ogrid[y0:y1, x0:x1]
        dist = ((lx - ix) / rx) ** 2 + ((ly - iy) / ry) ** 2
        island = dist < (0.85 + rng.random(dist.shape) * 0.25)
        world.tiles[y0:y1, x0:x1][island] = Tile.ASH

    # Carve rugged irregular lava pockets inside Ash masses (never smooth ovals).
    for _ in range(110):
        px = int(rng.integers(20, w - 20))
        py = int(rng.integers(h - 90, h - 14))
        rx = int(rng.integers(8, 22))
        ry = int(rng.integers(4, 11))
        x0, x1 = max(2, px - rx), min(w - 2, px + rx + 1)
        y0, y1 = max(uw_top + 20, py - ry), min(h - 4, py + ry + 1)
        ly, lx = np.ogrid[y0:y1, x0:x1]
        dist = ((lx - px) / rx) ** 2 + ((ly - py) / ry) ** 2
        pocket = (dist + rng.random(dist.shape) * 0.36) < 0.96
        world.tiles[y0:y1, x0:x1][pocket & (world.tiles[y0:y1, x0:x1] == Tile.ASH)] = Tile.AIR

    # 4. Discrete jagged TileRunner Hellstone ore veins inside Ash (not blocky squares).
    for _ in range(280):
        _deposit_runner(
            world,
            rng,
            int(rng.integers(15, w - 15)),
            int(rng.integers(h - 170, h - 6)),
            int(rng.integers(4, 9)),
            int(rng.integers(4, 11)),
            Tile.HELLSTONE,
            _ASH_HOST,
        )

    # 5. Fill open lower basins with Lava.
    lava_air = (yy >= lava_line) & (world.tiles == Tile.AIR)
    world.liquid_kind[lava_air] = Liquid.LAVA
    world.liquid_amount[lava_air] = 255

    # 6. HellFort-style irregular multi-wing Ruined Houses across central 50% (WorldGen.cs:33758).
    house_count = 0
    cursor = w // 4 + int(rng.integers(15, 45))
    right_limit = (w * 3) // 4 - 40
    while cursor < right_limit and house_count < 18:
        # 1 to 3 connected room columns (central tower + optional left/right wings)
        col_widths = [int(rng.integers(11, 18)) for _ in range(3)]
        has_left = bool(rng.integers(2))
        has_right = bool(rng.integers(2))
        active_cols = [c for c, ok in ((0, has_left), (1, True), (2, has_right)) if ok]
        base_y = int(np.clip(floors[min(w - 1, cursor)] + rng.integers(-8, 12), h - 95, h - 18))
        rare_hellstone = rng.random() < 0.25
        brick = Tile.HELLSTONE_BRICK if rare_hellstone else Tile.OBSIDIAN_BRICK
        wall = Wall.HELLSTONE if rare_hellstone else Wall.OBSIDIAN

        col_x = [cursor, cursor + col_widths[0] - 1, cursor + col_widths[0] + col_widths[1] - 2]
        min_x, max_x = w, 0
        min_y, max_y = h, 0
        for col in active_cols:
            rx0 = col_x[col]
            rw = col_widths[col]
            if rx0 + rw >= w - 12:
                continue
            stories = int(rng.integers(3, 6)) if col == 1 else int(rng.integers(2, 4))
            story_h = int(rng.integers(7, 11))
            col_top = max(int(ceilings[min(w - 1, rx0)]) + 4, base_y - stories * story_h)
            col_bot = min(h - 6, base_y + int(rng.integers(0, 10)))
            if col_bot - col_top < 10:
                continue
            world.tiles[col_top : col_bot + 1, rx0 : rx0 + rw] = brick
            world.tiles[col_top + 1 : col_bot, rx0 + 1 : rx0 + rw - 1] = Tile.AIR
            world.walls[col_top + 1 : col_bot, rx0 + 1 : rx0 + rw - 1] = wall
            # Internal floors with ladder/platform gaps.
            for fy in range(col_top + story_h, col_bot - 3, story_h):
                world.tiles[fy, rx0 + 1 : rx0 + rw - 1] = brick
                gap = rx0 + (2 if (fy // story_h) % 2 == 0 else max(2, rw - 5))
                world.tiles[fy, gap : min(rx0 + rw - 1, gap + 3)] = Tile.PLATFORM
            # Doorways & ruined breaches.
            door_y = min(col_bot - 1, max(col_top + 4, col_bot - story_h // 2))
            world.tiles[max(col_top + 1, door_y - 3) : door_y, rx0] = Tile.AIR
            world.tiles[max(col_top + 1, door_y - 3) : door_y, rx0 + rw - 1] = Tile.AIR
            # Warm torch sconce in dry upper stories.
            torch_y = col_top + 2
            torch_x = rx0 + rw // 2
            if (
                torch_y < lava_line - 2
                and torch_y < col_bot - 1
                and world.tiles[torch_y, torch_x] == Tile.AIR
            ):
                world.tiles[torch_y, torch_x] = Tile.TORCH
            # Ruined battlement crenellations on tower top.
            for bx in range(rx0 + 1, rx0 + rw - 1, 3):
                world.tiles[max(uw_top + 1, col_top - 2) : col_top, bx : bx + 2] = brick
            # Support piers reaching down into Ash floor.
            for sx in (rx0 + 1, rx0 + rw - 2):
                pier_bot = min(h - 2, max(col_bot + 2, int(floors[min(w - 1, sx)]) + 2))
                world.tiles[col_bot:pier_bot, sx] = brick
            min_x, max_x = min(min_x, rx0), max(max_x, rx0 + rw)
            min_y, max_y = min(min_y, col_top), max(max_y, col_bot + 2)

        if max_x > min_x and max_y > min_y:
            # Clear lava above lava_line inside tower; flood lower chambers below lava_line.
            world.liquid_kind[min_y:max_y, min_x:max_x] = Liquid.NONE
            world.liquid_amount[min_y:max_y, min_x:max_x] = 0
            if max_y > lava_line:
                fy0 = max(min_y, lava_line)
                air = world.tiles[fy0:max_y, min_x:max_x] == Tile.AIR
                world.liquid_kind[fy0:max_y, min_x:max_x][air] = Liquid.LAVA
                world.liquid_amount[fy0:max_y, min_x:max_x][air] = 255
            _add_clipped_marker(
                world, "Ruined house", min_x, min_y, max_x - min_x, max_y - min_y, "▥"
            )
            house_count += 1
        cursor += int(rng.integers(75, 135))

    world.metadata["ruined_house_count"] = house_count
    occupied = world.tiles != Tile.AIR
    world.liquid_amount[occupied], world.liquid_kind[occupied] = 0, Liquid.NONE


def _paint_structure(world, outer, inner, brick, wall, biome=None):
    """Paint the union once, so subsequent rooms cannot seal earlier halls."""
    world.tiles[outer] = brick
    world.walls[outer] = wall
    world.tiles[inner] = Tile.AIR
    world.liquid_amount[outer] = 0
    world.liquid_kind[outer] = Liquid.NONE
    if biome is not None:
        world.biomes[outer] = biome


def _box(mask, x, y, rx, ry):
    h, w = mask.shape
    mask[
        max(1, int(y - ry)) : min(h - 1, int(y + ry) + 1),
        max(1, int(x - rx)) : min(w - 1, int(x + rx) + 1),
    ] = True


def _hall(outer, inner, start, end, radius, shell):
    distance = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
    for t in np.linspace(0, 1, max(2, int(distance) + 1)):
        x, y = start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t
        _box(outer, x, y, radius + shell, radius + shell)
        _box(inner, x, y, radius, radius)


def _marker(world, name, mask, symbol):
    yy, xx = np.nonzero(mask)
    if len(xx):
        _add_clipped_marker(
            world,
            name,
            int(xx.min()),
            int(yy.min()),
            int(xx.max() - xx.min() + 1),
            int(yy.max() - yy.min() + 1),
            symbol,
        )


def dungeon(world, rng):
    """Source-informed Legacy Dungeon: sloped foundation mound, facade, and deep labyrinth.

    Source: LegacyDungeonEntrance.cs:80-660, LegacyDungeonLayoutProvider.cs:15-106.
    """
    del rng
    h, w = world.shape
    outer = np.zeros(world.shape, bool)
    inner = np.zeros(world.shape, bool)
    origin = int(world.metadata["dungeon_x"])
    surface = int(world.surface[origin])
    r = UnifiedRandom(int32(world.config.seed_value)).next
    inward = 1 if origin < w // 2 else -1

    # Choose classic Blue, Green, or Pink dungeon brick style.
    style_idx = r(3)
    brick, wall_type = (
        (Tile.DUNGEON_BRICK, Wall.DUNGEON),
        (Tile.DUNGEON_BRICK_GREEN, Wall.DUNGEON_GREEN),
        (Tile.DUNGEON_BRICK_PINK, Wall.DUNGEON_PINK),
    )[style_idx]
    world.metadata["dungeon_style"] = ("blue", "green", "pink")[style_idx]

    # 1. LegacyDungeonEntrance: twin-tower hall, courtyard, and sloped brick mound.
    ent_y = max(40, surface - 6)
    hall_w, hall_h = 26 + r(8), 18 + r(6)
    # Main entrance temple chamber
    _box(outer, origin, ent_y - hall_h // 2, hall_w // 2 + 4, hall_h // 2 + 4)
    _box(inner, origin, ent_y - hall_h // 2, hall_w // 2 - 2, hall_h // 2 - 2)
    # Left & right gothic corner towers + battlements (LegacyDungeonEntrance.cs:155-225)
    roof_y = ent_y - hall_h - 3
    for side in (-1, 1):
        tx = origin + side * (hall_w // 2 + 1)
        _box(outer, tx, roof_y - 4, 4, 6)
    for bx in range(origin - hall_w // 2, origin + hall_w // 2 + 1, 5):
        _box(outer, bx, roof_y - 1, 1, 2)
    # Forward Old Man courtyard facing world center
    court_x = origin + inward * (hall_w // 2 + 14)
    _box(outer, court_x, ent_y - 6, 14, 9)
    _box(inner, court_x, ent_y - 6, 12, 6)
    # Open doorway between main chamber and courtyard, and outer courtyard arch.
    _box(inner, origin + inward * (hall_w // 2), ent_y - 4, 5, 4)
    _box(inner, court_x + inward * 12, ent_y - 4, 4, 5)

    # Wide 45-degree sloped foundation pyramid beneath the entrance down to world_surface + 20.
    mound_top = ent_y + 2
    mound_bottom = min(world.layers.world_surface + 24, h - 350)
    base_half = hall_w // 2 + 18
    for row in range(mound_top, mound_bottom):
        depth = row - mound_top
        half = base_half + int(depth * 0.95)
        mx0 = max(2, origin - half)
        mx1 = min(w - 2, origin + half + 1)
        outer[row, mx0:mx1] = True

    # 2. Winding descending entrance stairwell down to the upper Caverns junction.
    shaft_nodes = [(origin, ent_y - 2)]
    sx, sy = float(origin), float(ent_y + 6)
    junction_y = world.layers.rock_layer + 25
    while sy < junction_y:
        nx = float(
            np.clip(
                sx + inward * r(4, 14) + r(-6, 7), max(80, origin - 90), min(w - 80, origin + 90)
            )
        )
        ny = min(float(junction_y), sy + r(18, 34))
        _hall(outer, inner, (int(sx), int(sy)), (int(nx), int(ny)), 5, 7)
        sx, sy = nx, ny
        shaft_nodes.append((int(sx), int(sy)))

    # 3. Sprawling deep Dungeon labyrinth (~105k-145k support, ~700-820 height).
    x, y = int(sx), int(sy)
    nodes = list(shaft_nodes)
    edges = [(list(a), list(b)) for a, b in zip(shaft_nodes, shaft_nodes[1:])]
    bounds_x = (max(95, origin - 255), min(w - 95, origin + 255))
    min_y = world.layers.world_surface + 55
    max_y = h - 255
    delay = 0
    room_centers: list[tuple[int, int, int]] = []

    def room(at):
        local = UnifiedRandom(r()).next
        strength = 18 + local(16)
        px, py = float(at[0]), float(at[1])
        dx, dy = local(-10, 11) * 0.1, local(-10, 11) * 0.1
        for _ in range(local(12, 22)):
            _box(outer, px, py, strength * 0.85 + 6, strength * 0.85 + 6)
            _box(inner, px, py, strength * 0.55, strength * 0.55)
            px = float(np.clip(px + dx, bounds_x[0] + 15, bounds_x[1] - 15))
            py = float(np.clip(py + dy, min_y + 15, max_y - 15))
            dx = max(-1.0, min(1.0, dx + local(-10, 11) * 0.05))
            dy = max(-1.0, min(1.0, dy + local(-10, 11) * 0.05))
        room_centers.append((int(at[0]), int(at[1]), int(strength * 0.55)))

    def hall(at, *, force_down: bool = False):
        local = UnifiedRandom(r()).next
        px, py = at
        length = 42 + local(55)
        radius = 4 + local(3)
        if local(5) == 0:
            radius, length = min(10, radius * 2), max(24, length // 2)
        # Look-ahead candidate selection favors unexplored space (preventing tight self-collapse).
        best_end = None
        best_score = -1e9
        for _try in range(4):
            direction = 3 if force_down else local(4)
            dx, dy = (
                (-1.0, local(-3, 4) * 0.12),
                (1.0, local(-3, 4) * 0.12),
                (local(-5, 6) * 0.12, -1.0),
                (local(-5, 6) * 0.12, 1.0),
            )[direction]
            if py < world.layers.rock_layer + 80 and dy < 0:
                dy = 1.0
            if py > max_y - 45 and dy > 0:
                dy = -0.8
            ex = int(np.clip(px + dx * length, *bounds_x))
            ey = int(np.clip(py + dy * length, min_y, max_y))
            # Score prefers unvisited territory and deep vertical extent.
            unvisited = 0.0 if outer[ey, ex] else 1.0
            dist_moved = math.hypot(ex - px, ey - py)
            score = unvisited * 80.0 + dist_moved * 0.6 + (ey - world.layers.rock_layer) * 0.08
            if score > best_score:
                best_score = score
                best_end = (ex, ey)
        end = best_end or at
        _hall(outer, inner, at, end, radius, 6)
        edges.append((list(at), list(end)))
        nodes.append(end)
        return end

    room((x, y))
    step_budget = w // 44 + r(w // 150)  # ~95-123 steps -> matches vanilla ~110k-145k support
    for step_idx in range(step_budget):
        delay = max(0, delay - 1)
        if delay == 0 and r(3) == 0:
            delay = 5
            if r(2) == 0:
                branch = hall((x, y))
                if r(2) == 0:
                    branch = hall(branch)
                room(branch)
            else:
                room((x, y))
        else:
            x, y = hall((x, y), force_down=(step_idx < 5 and y < h - 420))
    room((x, y))

    _paint_structure(world, outer, inner, brick, wall_type, Biome.DUNGEON)
    # Clear courtyard entrance opening into the sky/surface.
    door_x0 = max(1, min(origin, court_x) - 18) if inward < 0 else max(1, court_x + 8)
    door_x1 = min(w - 1, door_x0 + 10)
    world.tiles[max(1, ent_y - 10) : ent_y + 1, door_x0:door_x1] = Tile.AIR
    world.walls[max(1, ent_y - 10) : ent_y + 1, door_x0:door_x1] = Wall.NONE

    # Add Dungeon platforms, torches, cracked bricks, and floor spikes for visual authenticity.
    for rx, ry, rr in room_centers:
        # Shelf platforms across large chambers.
        if rr >= 8:
            py = ry
            px0, px1 = max(2, rx - rr + 1), min(w - 2, rx + rr)
            row_air = world.tiles[py, px0:px1] == Tile.AIR
            world.tiles[py, px0:px1][row_air] = Tile.PLATFORM
            world.tiles[py, max(px0, rx - 1) : min(px1, rx + 2)] = Tile.AIR
        # Warm dungeon sconce torch mounted inside chamber.
        ty = max(2, ry - max(2, rr // 2))
        if world.tiles[ty, rx] == Tile.AIR:
            world.tiles[ty, rx] = Tile.TORCH
        # Occasional cracked brick patches & corner spikes.
        if r(3) == 0:
            sy = min(h - 3, ry + rr)
            for sx_off in range(-rr // 2, rr // 2 + 1):
                sx_pos = int(np.clip(rx + sx_off, 2, w - 3))
                if world.tiles[sy, sx_pos] == brick and world.tiles[sy - 1, sx_pos] == Tile.AIR:
                    world.tiles[sy - 1, sx_pos] = Tile.SPIKE

    _marker(world, "Dungeon", outer, "D")
    world.metadata["dungeon_graph"] = {"nodes": nodes, "edges": edges}


def shimmer(world, rng):
    """Aether cavern on the true outer Jungle-side edge (WorldGen.cs:15724, 36081)."""
    h, w = world.shape
    dungeon_left = world.metadata["dungeon_side"] == "left"
    # Source: 0.89W..W-200 when dungeon is left; 200..0.11W when dungeon is right.
    x_min, x_max = (round(w * 0.87), w - 200) if dungeon_left else (200, round(w * 0.13))
    y_min = (world.layers.world_surface + world.layers.rock_layer) // 2 + 50
    y_max = min(((h - 250) * 2 + world.layers.rock_layer) // 3, h - 410)
    if y_max <= y_min:
        y_max = y_min + 40

    cx = int(rng.integers(x_min, max(x_min + 1, x_max)))
    cy = int(rng.integers(y_min, max(y_min + 1, y_max)))

    variant = int(rng.integers(2))
    vault_scale = (0.55 if variant == 0 else 0.60) * (1.05 - rng.random() * 0.1)
    vault_y_squash = (2.0 if variant == 0 else 1.3) * (1.05 - rng.random() * 0.1)
    pool_scale = 0.30 * (1.0 - rng.random() * 0.1)
    radius = int(rng.integers(105, 124))
    pool_r = int(radius * pool_scale)
    vault_r = int(radius * vault_scale)
    corridor_h = int(rng.integers(9, 13))

    x0, x1 = max(2, cx - radius), min(w - 2, cx + radius + 1)
    y0, y1 = max(world.layers.world_surface + 15, cy - radius), min(h - 210, cy + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx = np.abs(xx - cx).astype(np.float32)
    dy = np.abs(yy - cy).astype(np.float32)
    jitter = (1.0 + rng.random((y1 - y0, x1 - x0)) * 0.02).astype(np.float32)

    # Outer stone shell (y-scaled 1.4 above, 1.2 below).
    y_factor = np.where(yy <= cy, 1.4, 1.2).astype(np.float32)
    shell_dist = np.sqrt((dx * jitter) ** 2 + (dy * y_factor * jitter) ** 2)
    shell = shell_dist < radius

    # Upper arched vault + flat central gallery.
    vault_dist = np.sqrt((dx * jitter) ** 2 + (dy * vault_y_squash * jitter) ** 2)
    vault = ((yy > cy - corridor_h) & (yy < cy) & (dx < radius - 6)) | (
        (yy < cy) & (vault_dist < vault_r)
    )

    # Recessed curved Shimmer pool basin.
    pool_dist = np.sqrt((dx * jitter) ** 2 + (dy * 2.0 * jitter) ** 2)
    basin = (yy >= cy - 1) & (pool_dist < pool_r)

    region_tiles = world.tiles[y0:y1, x0:x1]
    region_walls = world.walls[y0:y1, x0:x1]
    region_liq = world.liquid_amount[y0:y1, x0:x1]
    region_kind = world.liquid_kind[y0:y1, x0:x1]

    region_tiles[shell] = Tile.STONE
    region_walls[shell_dist < radius * 0.9] = Wall.NONE
    region_liq[shell] = 0
    region_kind[shell] = Liquid.NONE
    region_tiles[vault | basin] = Tile.AIR

    # Fill basin with Shimmer (half-deep surface row = 127, deep = 255).
    shimmer_surface = basin & (yy == cy)
    shimmer_deep = basin & (yy > cy)
    region_kind[shimmer_surface | shimmer_deep] = Liquid.SHIMMER
    region_liq[shimmer_surface] = 127
    region_liq[shimmer_deep] = 255
    world.biomes[y0:y1, x0:x1][shell] = Biome.SHIMMER

    # Hanging stone stalactites above the shimmer pool (dramatic on variant 0, delicate on 1).
    step_span = int(rng.integers(10, 15)) if variant == 0 else int(rng.integers(12, 17))
    for sx in range(cx - pool_r - 6, cx + pool_r + 7, step_span):
        if not (x0 + 4 <= sx < x1 - 4):
            continue
        col_air = np.flatnonzero(world.tiles[y0:cy, sx] == Tile.AIR)
        if not len(col_air):
            continue
        sy = y0 + int(col_air[0]) - 2
        sw = int(rng.integers(4, 8)) if variant == 0 else int(rng.integers(2, 5))
        sh = int(rng.integers(12, 22)) if variant == 0 else int(rng.integers(6, 13))
        for step in range(sh):
            if sy + step >= cy - 4 or sw <= 0:
                break
            world.tiles[sy + step, max(x0, sx - sw) : min(x1, sx + sw + 1)] = Tile.STONE
            if step % 3 == 2:
                sw -= 1

    # Left and right Shimmer entry tunnels (ShimmerMakeBiomeOpening).
    for side in (-1, 1):
        ox = cx + side * (radius - 4)
        for step in range(28):
            tx = int(np.clip(ox + side * step, 3, w - 4))
            ty = int(np.clip(cy - corridor_h // 2 + int(math.sin(step * 0.25) * 2), 10, h - 220))
            world.tiles[ty - 3 : ty + 4, tx] = Tile.AIR

    # Crystalline Gem Trees along the stone banks flanking the Shimmer pool.
    for bank_x in (
        *range(cx - vault_r + 6, cx - pool_r - 2, 9),
        *range(cx + pool_r + 4, cx + vault_r - 5, 9),
    ):
        if not (x0 + 3 <= bank_x < x1 - 3):
            continue
        col = world.tiles[cy - 4 : cy + 4, bank_x]
        solids = np.flatnonzero(col == Tile.STONE)
        if not len(solids):
            continue
        ground = cy - 4 + int(solids[0])
        th = int(rng.integers(7, 14))
        top = ground - th
        if top > y0 + 3 and np.all(world.tiles[top:ground, bank_x] == Tile.AIR):
            world.tiles[top:ground, bank_x] = Tile.GEM_TREE
            # Side crystal branch on taller gem trees.
            if th >= 10:
                bdir = -1 if rng.integers(2) == 0 else 1
                by = top + th // 2
                if world.tiles[by, bank_x + bdir] == Tile.AIR:
                    world.tiles[by, bank_x + bdir] = Tile.GEM_TREE
                    if world.tiles[by - 1, bank_x + bdir] == Tile.AIR:
                        world.tiles[by - 1, bank_x + bdir] = Tile.GEM
            # Faceted diamond crystal crown (not a flat rectangle bar!).
            crown = (
                (0, -2),
                (-1, -1),
                (0, -1),
                (1, -1),
                (-2, 0),
                (-1, 0),
                (0, 0),
                (1, 0),
                (2, 0),
                (-1, 1),
                (1, 1),
            )
            for dx_c, dy_c in crown:
                cx_t, cy_t = bank_x + dx_c, top + dy_c
                if world.tiles[cy_t, cx_t] == Tile.AIR:
                    world.tiles[cy_t, cx_t] = Tile.GEM
    # Scattered Aetherium crystalline veins lining the shimmer pool floor.
    pool_floor = (region_tiles == Tile.STONE) & np.roll(shimmer_deep, 1, axis=0)
    aeth_pick = pool_floor & (rng.random(pool_floor.shape) < 0.35)
    region_tiles[aeth_pick] = Tile.AETHERIUM

    _add_clipped_marker(world, "Aether", x0, y0, x1 - x0, y1 - y0, "A")
    world.metadata["shimmer_position"] = [cx, cy]


def hives(world, rng):
    """Multi-lobe organic Jungle Bee Hives with honey pools (HiveBiome-informed)."""
    h, w = world.shape
    center = int(world.metadata["jungle_x"])
    half = 480
    target = int(rng.integers(6, 9))
    placed = 0
    for _ in range(target * 12):
        if placed >= target:
            break
        cx = int(rng.integers(max(360, center - half), min(w - 360, center + half)))
        cy = int(rng.integers(world.layers.rock_layer + 20, world.layers.underworld - 60))
        if not _can_place(world, cx - 34, cy - 28, 68, 56, padding=4):
            continue
        # Require Jungle neighborhood.
        if world.biomes[cy, cx] != Biome.JUNGLE:
            continue
        outer = np.zeros(world.shape, dtype=bool)
        inner = np.zeros(world.shape, dtype=bool)
        px, py = float(cx), float(cy)
        for _ in range(int(rng.integers(3, 6))):
            rx, ry = int(rng.integers(12, 20)), int(rng.integers(10, 16))
            x0, x1 = max(2, int(px - rx - 4)), min(w - 2, int(px + rx + 5))
            y0, y1 = max(2, int(py - ry - 4)), min(h - 2, int(py + ry + 5))
            yy, xx = np.ogrid[y0:y1, x0:x1]
            dist = ((xx - px) / rx) ** 2 + ((yy - py) / ry) ** 2
            jitter = rng.random(dist.shape) * 0.14
            outer[y0:y1, x0:x1] |= dist + jitter <= 1.25
            inner[y0:y1, x0:x1] |= dist + jitter <= 0.72
            px += float(rng.integers(-12, 13))
            py += float(rng.integers(-8, 9))
        ys, xs = np.nonzero(outer)
        if not len(xs):
            continue
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        world.tiles[y0:y1, x0:x1][outer[y0:y1, x0:x1]] = Tile.HIVE
        world.tiles[y0:y1, x0:x1][inner[y0:y1, x0:x1]] = Tile.AIR
        world.walls[y0:y1, x0:x1][outer[y0:y1, x0:x1]] = Wall.HIVE
        honey_y = (y0 + y1) // 2 + 2
        honey = inner[honey_y:y1, x0:x1]
        world.liquid_kind[honey_y:y1, x0:x1][honey] = Liquid.HONEY
        world.liquid_amount[honey_y:y1, x0:x1][honey] = 255
        _add_clipped_marker(world, "Hive", x0, y0, x1 - x0, y1 - y0, "H")
        placed += 1


def spider_caves(world, rng):
    """Organic irregular Spider Nests with wall-clustered Cobwebs."""
    h, w = world.shape
    target = int(rng.integers(5, 8))
    placed = 0
    for _ in range(target * 10):
        if placed >= target:
            break
        cx = int(rng.integers(380, w - 380))
        cy = int(rng.integers(world.layers.rock_layer + 25, world.layers.underworld - 65))
        if not _can_place(world, cx - 36, cy - 26, 72, 52, padding=4):
            continue
        mask = np.zeros(world.shape, dtype=bool)
        px, py = float(cx), float(cy)
        for _ in range(int(rng.integers(4, 7))):
            rx, ry = int(rng.integers(12, 22)), int(rng.integers(8, 15))
            x0, x1 = max(2, int(px - rx)), min(w - 2, int(px + rx + 1))
            y0, y1 = max(2, int(py - ry)), min(h - 2, int(py + ry + 1))
            yy, xx = np.ogrid[y0:y1, x0:x1]
            dist = ((xx - px) / rx) ** 2 + ((yy - py) / ry) ** 2
            mask[y0:y1, x0:x1] |= dist + rng.random(dist.shape) * 0.25 <= 1.0
            px += float(rng.integers(-14, 15))
            py += float(rng.integers(-8, 9))
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        local = world.tiles[y0:y1, x0:x1]
        sub = mask[y0:y1, x0:x1]
        editable = sub & (_CARVABLE_SMALL[local] | (local == Tile.AIR))
        local[editable] = Tile.AIR
        world.walls[y0:y1, x0:x1][sub] = Wall.SPIDER
        # Cluster cobwebs near cavern walls/ceilings rather than uniform white speckles.
        solid = local != Tile.AIR
        near_edge = (
            np.roll(solid, 1, axis=0)
            | np.roll(solid, -1, axis=0)
            | np.roll(solid, 1, axis=1)
            | np.roll(solid, -1, axis=1)
            | np.roll(solid, 2, axis=0)
        )
        webs = editable & (
            (near_edge & (rng.random(local.shape) < 0.42)) | (rng.random(local.shape) < 0.05)
        )
        local[webs] = Tile.COBWEB
        _add_clipped_marker(world, "Spider cave", x0, y0, x1 - x0, y1 - y0, "✣")
        placed += 1


def _plant_palm_tree(world, rng, x: int, y: int) -> None:
    """Curved coastal/oasis Palm Tree with sweeping arched fronds."""
    h, w = world.shape
    th = int(rng.integers(10, 18))
    if y - th < 3 or x < 6 or x >= w - 6:
        return
    if world.liquid_amount[y - 1, x] > 0:
        return
    lean = -1 if rng.integers(2) == 0 else 1
    curve = float(rng.uniform(0.14, 0.28)) * lean
    # Check approximate clearance along curved trunk.
    coords: list[tuple[int, int]] = []
    for step in range(1, th + 1):
        tx = int(round(x + curve * ((step / th) ** 1.6) * th))
        ty = y - step
        if not (2 <= tx < w - 2 and 2 <= ty < h - 2) or world.tiles[ty, tx] != Tile.AIR:
            return
        coords.append((ty, tx))
    for ty, tx in coords:
        world.tiles[ty, tx] = Tile.PALM_TREE
    top_y, top_x = coords[-1]
    # Sweeping arched palm fronds drooping left, right, and upward.
    fronds = (
        (-4, 1),
        (-3, 0),
        (-2, -1),
        (-1, -1),
        (0, -2),
        (1, -1),
        (2, -1),
        (3, 0),
        (4, 1),
        (-3, 1),
        (-2, 0),
        (2, 0),
        (3, 1),
        (-1, -2),
        (1, -2),
        (0, -1),
    )
    for dx, dy in fronds:
        fx, fy = top_x + dx, top_y + dy
        if 1 <= fx < w - 1 and 1 <= fy < h - 1 and world.tiles[fy, fx] == Tile.AIR:
            world.tiles[fy, fx] = Tile.PALM_LEAF


def _plant_biome_tree(world, rng, x: int, y: int, ground: Tile) -> None:
    """Grow biome-distinct tree silhouettes (Oak, Boreal Pine, Mahogany, Evil, Hallow, Palm)."""
    h, w = world.shape
    if ground is Tile.SAND:
        _plant_palm_tree(world, rng, x, y)
        return

    if ground is Tile.SNOW:
        # Tiered conical Boreal Pine.
        th = int(rng.integers(11, 21))
        top = max(3, y - th)
        if not np.all(world.tiles[top:y, x] == Tile.AIR):
            return
        world.tiles[top:y, x] = Tile.BOREAL_TREE
        crown_bottom = y - max(3, th // 4)
        crown_h = max(6, crown_bottom - top + 2)
        for row in range(max(1, top - 2), crown_bottom + 1):
            frac = (row - (top - 2)) / max(1, crown_h)
            # Sawtooth tiered boughs widening toward base.
            tier_notch = 1 if (row - top) % 3 == 0 and frac > 0.2 else 0
            half = max(0, int(round(frac * 4.2)) - tier_notch)
            for dx in range(-half, half + 1):
                lx = x + dx
                if 1 <= lx < w - 1 and world.tiles[row, lx] == Tile.AIR:
                    world.tiles[row, lx] = Tile.BOREAL_LEAF
        return

    if ground is Tile.JUNGLE_GRASS:
        # Tall spreading umbrella Rich Mahogany + hanging jungle vines.
        th = int(rng.integers(14, 24))
        top = max(3, y - th)
        if not np.all(world.tiles[top:y, x] == Tile.AIR):
            return
        world.tiles[top:y, x] = Tile.MAHOGANY_TREE
        # Forked upper branches.
        for side in (-1, 1):
            for step in range(1, 3):
                bx, by = x + side * step, top + 2 - step
                if 1 <= bx < w - 1 and 1 <= by < h - 1 and world.tiles[by, bx] == Tile.AIR:
                    world.tiles[by, bx] = Tile.MAHOGANY_TREE
        crx = int(rng.integers(5, 8))
        cry = int(rng.integers(2, 4))
        cy0, cy1 = max(1, top - cry), min(h - 1, top + 2)
        cx0, cx1 = max(1, x - crx), min(w - 1, x + crx + 1)
        yy, xx = np.ogrid[cy0:cy1, cx0:cx1]
        canopy = ((xx - x) / crx) ** 2 + ((yy - (top - 1)) / max(1.5, cry + 0.6)) ** 2 <= (
            0.95 + rng.random((cy1 - cy0, cx1 - cx0)) * 0.22
        )
        patch = world.tiles[cy0:cy1, cx0:cx1]
        patch[canopy & (patch == Tile.AIR)] = Tile.MAHOGANY_LEAF
        # Hanging vines from outer canopy underside.
        for vx in range(max(2, x - crx + 1), min(w - 2, x + crx), 2):
            if vx == x or rng.random() > 0.45:
                continue
            if world.tiles[top + 1, vx] == Tile.MAHOGANY_LEAF:
                vlen = int(rng.integers(3, 8))
                for step in range(1, vlen + 1):
                    vy = top + 1 + step
                    if vy >= y - 1 or world.tiles[vy, vx] != Tile.AIR:
                        break
                    world.tiles[vy, vx] = Tile.VINE
        return

    style_map = {
        Tile.GRASS: (Tile.TREE, Tile.LEAF, 10, 20, 3, 6, 3, 5, False),
        Tile.CORRUPT_GRASS: (Tile.EBONWOOD_TREE, Tile.EBONWOOD_LEAF, 10, 19, 3, 5, 3, 5, True),
        Tile.CRIMSON_GRASS: (Tile.SHADEWOOD_TREE, Tile.SHADEWOOD_LEAF, 10, 19, 3, 6, 3, 5, True),
        Tile.HALLOW_GRASS: (Tile.PEARLWOOD_TREE, Tile.PEARLWOOD_LEAF, 12, 22, 3, 5, 4, 6, False),
    }
    trunk_tile, leaf_tile, h_lo, h_hi, rx_lo, rx_hi, ry_lo, ry_hi, gnarled = style_map[ground]
    th = int(rng.integers(h_lo, h_hi))
    top = max(3, y - th)
    if not np.all(world.tiles[top:y, x] == Tile.AIR):
        return
    cur_x = x
    for row in range(y - 1, top - 1, -1):
        if gnarled and (y - row) in (th // 2, th // 2 + 1) and rng.random() < 0.35:
            nx = int(np.clip(cur_x + (-1 if rng.integers(2) == 0 else 1), 2, w - 3))
            if world.tiles[row, nx] == Tile.AIR:
                cur_x = nx
        world.tiles[row, cur_x] = trunk_tile
    # Small side branches on taller trees.
    for by in range(top + 3, y - 3, 4):
        if rng.random() < 0.45:
            bdir = -1 if rng.integers(2) == 0 else 1
            bx = cur_x + bdir
            if 1 <= bx < w - 1 and world.tiles[by, bx] == Tile.AIR:
                world.tiles[by, bx] = trunk_tile
                if 1 <= bx + bdir < w - 1 and world.tiles[by - 1, bx + bdir] == Tile.AIR:
                    world.tiles[by - 1, bx + bdir] = leaf_tile
    crx = int(rng.integers(rx_lo, rx_hi))
    cry = int(rng.integers(ry_lo, ry_hi))
    cy0, cy1 = max(1, top - cry), min(h - 1, top + cry + 1)
    cx0, cx1 = max(1, cur_x - crx), min(w - 1, cur_x + crx + 1)
    yy, xx = np.ogrid[cy0:cy1, cx0:cx1]
    if ground is Tile.HALLOW_GRASS:
        # Tapered teardrop Hallow crown.
        canopy = ((xx - cur_x) / max(1.5, crx * 0.85)) ** 2 + (
            (yy - (top - 1)) / max(2.0, cry * 1.15)
        ) ** 2 <= (0.9 + rng.random((cy1 - cy0, cx1 - cx0)) * 0.2)
    else:
        canopy = ((xx - cur_x) / crx) ** 2 + ((yy - top) / cry) ** 2 <= (
            0.90 + rng.random((cy1 - cy0, cx1 - cx0)) * 0.26
        )
    patch = world.tiles[cy0:cy1, cx0:cx1]
    patch[canopy & (patch == Tile.AIR)] = leaf_tile


_TREE_BLOCKERS = (
    Tile.LIVING_WOOD,
    Tile.LEAF,
    Tile.TREE,
    Tile.BOREAL_TREE,
    Tile.BOREAL_LEAF,
    Tile.PALM_TREE,
    Tile.PALM_LEAF,
    Tile.MAHOGANY_TREE,
    Tile.MAHOGANY_LEAF,
    Tile.EBONWOOD_TREE,
    Tile.EBONWOOD_LEAF,
    Tile.SHADEWOOD_TREE,
    Tile.SHADEWOOD_LEAF,
    Tile.PEARLWOOD_TREE,
    Tile.PEARLWOOD_LEAF,
    Tile.SKY_BRICK,
    Tile.PYRAMID_BRICK,
    *DUNGEON_TILES,
)


def planting_trees(world, rng):
    """Biome-distinct surface trees (Oak, Boreal Pine, Mahogany, Evil, Hallow) + Island trees."""
    h, w = world.shape
    tree_hosts = (
        Tile.GRASS,
        Tile.JUNGLE_GRASS,
        Tile.SNOW,
        Tile.CORRUPT_GRASS,
        Tile.CRIMSON_GRASS,
        Tile.HALLOW_GRASS,
    )
    spawn_x = int(world.metadata.get("spawn_x", w // 2))
    x = 340 + int(rng.integers(4, 14))
    while x < w - 340:
        if abs(x - spawn_x) <= 5:
            x += int(rng.integers(7, 14))
            continue
        y = int(world.surface[x])
        if 15 <= y < h - 20 and world.tiles[y, x] in tree_hosts:
            hood = world.tiles[max(0, y - 18) : min(h, y + 3), max(0, x - 4) : min(w, x + 5)]
            if not np.any(np.isin(hood, _TREE_BLOCKERS)):
                _plant_biome_tree(world, rng, x, y, Tile(int(world.tiles[y, x])))
        x += int(rng.integers(7, 16))

    # Plant small oaks on exposed grass ledges of Floating Islands (avoiding Sky Houses).
    for marker in world.structures:
        if marker.kind != "Floating island":
            continue
        ix0, ix1 = max(5, marker.x + 4), min(w - 5, marker.x + marker.width - 4)
        iy0, iy1 = max(5, marker.y - 4), min(h - 10, marker.y + marker.height)
        for ix in range(ix0, ix1, 9):
            col = world.tiles[iy0:iy1, ix]
            grass_rows = np.flatnonzero(col == Tile.GRASS)
            if not len(grass_rows):
                continue
            gy = iy0 + int(grass_rows[0])
            hood = world.tiles[max(0, gy - 14) : min(h, gy + 2), max(0, ix - 4) : min(w, ix + 5)]
            if not np.any(np.isin(hood, _TREE_BLOCKERS)):
                _plant_biome_tree(world, rng, ix, gy, Tile.GRASS)


def coastal_plants(world, rng):
    """Multi-arm Desert Saguaro Cacti + curved coastal Ocean Palm Trees."""
    h, w = world.shape
    spawn_x = int(world.metadata.get("spawn_x", w // 2))

    # 1. Multi-arm Desert Cacti on dry Desert Sand.
    x = 345
    while x < w - 345:
        if abs(x - spawn_x) <= 6:
            x += 8
            continue
        y = int(world.surface[x])
        if (
            15 <= y < h - 25
            and world.tiles[y, x] == Tile.SAND
            and world.biomes[y, x] == Biome.DESERT
            and world.liquid_amount[y - 1, x] == 0
        ):
            hood = world.tiles[max(0, y - 10) : min(h, y + 2), max(0, x - 3) : min(w, x + 4)]
            if not np.any(np.isin(hood, (Tile.CACTUS, Tile.PYRAMID_BRICK, *_TREE_BLOCKERS))):
                ch = int(rng.integers(4, 9))
                if y - ch >= 3 and np.all(world.tiles[y - ch : y, x] == Tile.AIR):
                    world.tiles[y - ch : y, x] = Tile.CACTUS
                    # 1 or 2 asymmetric saguaro arms stepping out and climbing.
                    for side in (-1, 1):
                        if rng.random() < 0.65:
                            arm_y = y - int(rng.integers(2, max(3, ch - 1)))
                            arm_h = int(rng.integers(2, 5))
                            ax = x + side
                            if 2 <= ax < w - 2 and world.tiles[arm_y, ax] == Tile.AIR:
                                world.tiles[arm_y, ax] = Tile.CACTUS
                                outer_x = ax + side if rng.random() < 0.45 else ax
                                if 1 <= outer_x < w - 1:
                                    for step in range(arm_h):
                                        ay = arm_y - step
                                        if ay >= 2 and world.tiles[ay, outer_x] == Tile.AIR:
                                            world.tiles[ay, outer_x] = Tile.CACTUS
                x += int(rng.integers(9, 20))
                continue
        x += 3

    # 2. Leaning Palm Trees along dry Ocean Beach shores.
    for start, end in ((12, 345), (w - 345, w - 12)):
        px = start + int(rng.integers(4, 14))
        while px < end:
            y = int(world.surface[px])
            if (
                20 <= y < h - 25
                and world.tiles[y, px] == Tile.SAND
                and world.liquid_amount[y - 1, px] == 0
                and np.all(world.liquid_amount[max(0, y - 5) : y, px] == 0)
            ):
                hood = world.tiles[max(0, y - 16) : min(h, y + 2), max(0, px - 5) : min(w, px + 6)]
                if not np.any(np.isin(hood, _TREE_BLOCKERS)):
                    _plant_palm_tree(world, rng, px, y)
                    px += int(rng.integers(14, 26))
                    continue
            px += 4


def stalactites(world, rng):
    """Hanging Ice Biome icicles (1-3 tiles) and Stone/Marble/Granite/Sandstone stalactites."""
    h, w = world.shape
    y0 = max(20, world.layers.world_surface - 15)
    y1 = min(h - 10, world.layers.underworld - 8)
    region = world.tiles[y0:y1, :]
    walls = world.walls[y0:y1, :]
    protected_wall = np.isin(
        walls, (Wall.DUNGEON, Wall.DUNGEON_GREEN, Wall.DUNGEON_PINK, Wall.LIHZAHRD, Wall.WOOD)
    )
    air_below = np.zeros_like(region, dtype=bool)
    air_below[:-1] = (region[1:] == Tile.AIR) & ~protected_wall[1:]

    # 1. Ice Biome icicles (1-3 tile hanging spears beneath Snow/Ice ceilings).
    ice_ceil = np.isin(region, (Tile.ICE, Tile.SNOW)) & air_below
    iy, ix = np.nonzero(ice_ceil)
    if len(ix):
        keep = rng.random(len(ix)) < 0.16
        last_x = -10
        last_y = -10
        for r_idx, c_idx in zip(iy[keep], ix[keep], strict=True):
            ry, rx = y0 + int(r_idx), int(c_idx)
            if ry == last_y and abs(rx - last_x) < 2:
                continue
            length = int(rng.integers(1, 4))
            for step in range(1, length + 1):
                if (
                    ry + step >= y1
                    or world.tiles[ry + step, rx] != Tile.AIR
                    or world.liquid_amount[ry + step, rx] > 0
                ):
                    break
                world.tiles[ry + step, rx] = Tile.ICICLE
            last_x, last_y = rx, ry

    # 2. Stone/Marble/Granite/Sandstone cavern stalactites (1-2 tiles).
    stone_ceil = (
        np.isin(
            region,
            (
                Tile.STONE,
                Tile.MARBLE,
                Tile.GRANITE,
                Tile.SANDSTONE,
                Tile.HARDENED_SAND,
                *_MOSS_VARIANTS,
            ),
        )
        & air_below
    )
    sy, sx = np.nonzero(stone_ceil)
    if len(sx):
        keep = rng.random(len(sx)) < 0.055
        last_x = -10
        last_y = -10
        for r_idx, c_idx in zip(sy[keep], sx[keep], strict=True):
            ry, rx = y0 + int(r_idx), int(c_idx)
            if ry == last_y and abs(rx - last_x) < 3:
                continue
            length = 2 if rng.random() < 0.45 else 1
            for step in range(1, length + 1):
                if (
                    ry + step >= y1
                    or world.tiles[ry + step, rx] != Tile.AIR
                    or world.liquid_amount[ry + step, rx] > 0
                ):
                    break
                world.tiles[ry + step, rx] = Tile.STALACTITE
            last_x, last_y = rx, ry


def buried_chests(world, rng):
    """Biome-matched Underground Cabins with beams, platforms, torches, cobwebs, and chests."""
    from terraexplorer.generation import _place_surface_objects

    h, w = world.shape
    target_houses = 26
    placed_houses = 0
    for _ in range(target_houses * 32):
        if placed_houses >= target_houses:
            break
        rw = int(rng.integers(22, 34))
        rh = int(rng.integers(12, 19))
        x = int(rng.integers(360, w - 360 - rw))
        y = int(
            rng.integers(
                world.layers.world_surface + 35,
                max(world.layers.world_surface + 40, world.layers.underworld - rh - 12),
            )
        )
        if not _can_place(world, x, y, rw, rh, padding=9):
            continue
        local_tiles = world.tiles[y : y + rh, x : x + rw]
        air_share = float(np.mean(local_tiles == Tile.AIR))
        if not 0.10 <= air_share <= 0.80 or np.any(world.liquid_amount[y : y + rh, x : x + rw] > 0):
            continue

        biome = Biome(int(world.biomes[y + rh // 2, x + rw // 2]))
        frame_tile, back_wall = {
            Biome.SNOW: (Tile.BOREAL_TREE, Wall.WOOD),
            Biome.DESERT: (Tile.PYRAMID_BRICK, Wall.SANDSTONE),
            Biome.JUNGLE: (Tile.MAHOGANY_TREE, Wall.JUNGLE),
            Biome.MUSHROOM: (Tile.WOOD, Wall.MUSHROOM),
        }.get(biome, (Tile.WOOD, Wall.WOOD))

        # Shell + cleared interior + backwall.
        world.tiles[y : y + rh, x : x + rw] = frame_tile
        world.tiles[y + 1 : y + rh - 1, x + 1 : x + rw - 1] = Tile.AIR
        world.walls[y + 1 : y + rh - 1, x + 1 : x + rw - 1] = back_wall
        world.liquid_amount[y : y + rh, x : x + rw] = 0
        world.liquid_kind[y : y + rh, x : x + rw] = Liquid.NONE

        # Optional upper floor platform with stair opening.
        if rh >= 15:
            mid_y = y + rh // 2
            world.tiles[mid_y, x + 1 : x + rw - 1] = Tile.PLATFORM
            stair_x = x + 3 if placed_houses % 2 == 0 else x + rw - 6
            world.tiles[mid_y, stair_x : stair_x + 3] = Tile.AIR
            # Upper-floor torch sconce.
            world.tiles[y + 2, x + rw // 2] = Tile.TORCH

        # Doorway breach on one side, chest + warm torch + cobwebs inside.
        door_left = bool(rng.integers(2))
        door_x = x if door_left else x + rw - 1
        world.tiles[y + rh - 4 : y + rh - 1, door_x] = Tile.AIR
        chest_x = x + rw - 4 if door_left else x + 3
        world.tiles[y + rh - 2, chest_x] = Tile.CHEST
        torch_x = x + rw // 2
        world.tiles[y + rh - 4, torch_x] = Tile.TORCH
        # Abandoned ceiling-corner cobwebs.
        for wx, wy in ((x + 1, y + 1), (x + 2, y + 1), (x + rw - 2, y + 1), (x + rw - 2, y + 2)):
            if world.tiles[wy, wx] == Tile.AIR:
                world.tiles[wy, wx] = Tile.COBWEB

        _add_clipped_marker(world, "Underground cabin", x, y, rw, rh, "⌂")
        placed_houses += 1

    world.metadata["underground_cabin_count"] = placed_houses
    _place_surface_objects(world, rng, Tile.CHEST, max(0, 72 - placed_houses))


def apply_meteorite(world, x: int, rng) -> StructureMarker:
    """Source-accurate WorldGen.meteor crater geometry (WorldGen.cs:6690-6740).

    Outer meteorite rim radius 17..22 tiles with organic edge jitter; inner
    excavated crater radius 8..13 tiles.
    """
    h, w = world.shape
    y = int(world.surface[x])
    outer_r = int(rng.integers(17, 23))
    inner_r = int(rng.integers(8, 14))
    pad = outer_r + 6
    x0, x1 = max(2, x - pad), min(w - 2, x + pad + 1)
    y0, y1 = max(2, y - pad), min(h - 2, y + pad + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - x).astype(np.float32) ** 2 + (yy - y).astype(np.float32) ** 2)

    top_cut_outer = y - 5 + rng.integers(-2, 3, size=(1, x1 - x0))
    outer_mask = (yy > top_cut_outer) & (
        dist < outer_r * 0.9 + rng.integers(-4, 5, size=dist.shape)
    )
    top_cut_inner = y - 4 + rng.integers(-2, 3, size=(1, x1 - x0))
    inner_mask = (yy > top_cut_inner) & (
        dist < inner_r * 0.8 + rng.integers(-3, 4, size=dist.shape)
    )

    local = world.tiles[y0:y1, x0:x1]
    solid_before = local != Tile.AIR
    # Convert solid ground in outer rim to Meteorite ore; clear non-solid & inner crater.
    local[outer_mask & solid_before] = Tile.METEORITE
    local[outer_mask & ~solid_before] = Tile.AIR
    local[inner_mask] = Tile.AIR
    world.liquid_amount[y0:y1, x0:x1][outer_mask | inner_mask] = 0
    world.liquid_kind[y0:y1, x0:x1][outer_mask | inner_mask] = Liquid.NONE
    # Scattered meteorite splinters just beyond crater rim.
    scatter = (
        solid_before
        & (dist >= outer_r * 0.85)
        & (dist <= outer_r * 1.18)
        & (yy > y - 4)
        & (rng.random(dist.shape) < 0.14)
    )
    local[scatter] = Tile.METEORITE

    marker = StructureMarker("Meteorite", x0, y0, x1 - x0, y1 - y0, "M")
    world.structures.append(marker)
    world.metadata["media_meteorite_x"] = x
    return marker


def jungle_temple(world, rng):
    """Variable non-overlapping rooms, increasing switchback rows, large final chamber."""
    h, w = world.shape
    r = UnifiedRandom(int32(world.config.seed_value)).next
    count, direction, row_count, row_used = r(10, 16), (-1 if r(2) else 1), r(1, 3), 0
    rooms = []
    x, y = 0, 0
    for index in range(count):
        rw, rh = r(25, 50), r(20, 35)
        rh = min(rw, rh)
        if index == count - 1:
            rw, rh = int(r(55, 65) * 1.6), int(r(45, 50) * 1.35)
        previous_w, previous_h = rooms[-1][2:] if rooms else (rw, rh)
        if row_used >= row_count:
            direction *= -1
            y += (previous_h + rh) // 2 + r(5, 12)
            x += r(-5, 6)
            row_count += 1
            row_used = 0
        else:
            x += direction * ((previous_w + rw) // 2 + r(5, 12))
            y += r(-3, 4)
        while any(
            abs(x - px) < (rw + pw) / 2 + 3 and abs(y - py) < (rh + ph) / 2 + 3
            for px, py, pw, ph in rooms
        ):
            y += 1
        rooms.append((x, y, rw, rh))
        row_used += 1
    left = min(x - rw // 2 for x, y, rw, rh in rooms) - 10
    top = min(y - rh // 2 for x, y, rw, rh in rooms) - 10
    right = max(x + rw // 2 for x, y, rw, rh in rooms) + 10
    bottom = max(y + rh // 2 for x, y, rw, rh in rooms) + 10
    target_x = int(
        np.clip(
            world.metadata["jungle_x"] + rng.integers(-170, 171),
            350 + (right - left) // 2,
            w - 350 - (right - left) // 2,
        )
    )
    target_y = int(
        rng.integers(
            world.layers.rock_layer, max(world.layers.rock_layer + 1, h - 230 - (bottom - top))
        )
    )
    ox, oy = target_x - (left + right) // 2, target_y - top
    rooms = [(x + ox, y + oy, rw, rh) for x, y, rw, rh in rooms]
    outer, inner = np.zeros(world.shape, bool), np.zeros(world.shape, bool)
    for x, y, rw, rh in rooms:
        _box(outer, x, y, rw // 2 + 12, rh // 2 + 10)
        _box(inner, x, y, rw // 2 - r(3, 8), rh // 2 - r(3, 8))
    for a, b in zip(rooms, rooms[1:]):
        _hall(outer, inner, a[:2], b[:2], 3, 9)
    # Chamfered thick outer Lihzahrd brick envelope across the room extent.
    ys_env, xs_env = np.nonzero(outer)
    if len(xs_env):
        ty0, ty1 = int(ys_env.min()), int(ys_env.max())
        tx0, tx1 = int(xs_env.min()), int(xs_env.max())
        chamfer = max(12, min((tx1 - tx0) // 5, (ty1 - ty0) // 4))
        for row in range(ty0, ty1 + 1):
            inset = max(0, chamfer - (row - ty0), chamfer - (ty1 - row))
            c0 = min(tx1, tx0 + inset)
            c1 = max(tx0, tx1 - inset)
            if c0 <= c1:
                outer[row, c0 : c1 + 1] = True
    _paint_structure(world, outer, inner, Tile.LIHZAHRD_BRICK, Wall.LIHZAHRD)
    # Warm Lihzahrd torch lights in temple chambers.
    for rx, ry, _rw, _rh in rooms:
        if 2 <= ry < h - 2 and 2 <= rx < w - 2 and world.tiles[ry, rx] == Tile.AIR:
            world.tiles[ry, rx] = Tile.TORCH
    _marker(world, "Jungle temple", outer, "T")
    world.metadata["temple_rooms"] = rooms
    world.metadata["temple_room_count"] = len(rooms)


class _ProductTree(LivingTreesReplay):
    """Reuse validated crown/root geometry; connected work is a product approximation."""

    def unsupported(self, method, *args):
        if method in ("PlaceTile", "PlaceSmallPile"):
            return False
        if method != "GrowLivingTree_MakePassage":
            return super().unsupported(method, *args)
        y, width, left, right, _patch = args
        x = (left + right) // 2
        start = y - 8
        end = min(self.height - 240, y + self.rng.next(80, 150))
        for row in range(start, end):
            if row % 14 == 0:
                x += self.rng.next(-1, 2)
            for column in range(x - 4, x + 5):
                self.place_wood(column, row, False)
                self.cells["wall"][column, row] = 244
            self.cells["sTileHeader"][x - 1 : x + 2, row] &= np.uint16(65503)
        direction = -1 if self.rng.next(2) else 1
        end_x = x + direction * self.rng.next(25, 65)
        for column in range(min(x, end_x) - 1, max(x, end_x) + 2):
            for row in range(end - 5, end + 4):
                self.place_wood(column, row, False)
                self.cells["wall"][column, row] = 244
            self.cells["sTileHeader"][column, end - 2 : end + 1] &= np.uint16(65503)
        for column in range(end_x - 12, end_x + 13):
            for row in range(end - 11, end + 4):
                self.place_wood(column, row, False)
                self.cells["wall"][column, row] = 244
            if end_x - 10 <= column <= end_x + 10:
                self.cells["sTileHeader"][column, end - 9 : end + 1] &= np.uint16(65503)
        return None


def living_trees(world, rng):
    """Project simplified state into a temporary tree geometry adapter, no oracle input."""
    del rng
    h, w = world.shape
    tree = _ProductTree.__new__(_ProductTree)
    tree.width, tree.height, tree.surface = w, h, world.layers.world_surface
    tree.rng = UnifiedRandom(int32(world.config.seed_value))
    tree.cells = np.zeros((w, h), dtype=RAW_DTYPE)
    tree.cells["type"] = 1
    mapping = {
        Tile.DIRT: 0,
        Tile.GRASS: 2,
        Tile.STONE: 1,
        Tile.LIVING_WOOD: 191,
        Tile.LEAF: 192,
        Tile.CLOUD: 189,
        Tile.RAIN_CLOUD: 196,
    }
    for tile, native in mapping.items():
        tree.cells["type"][world.tiles.T == tile] = native
    tree.cells["type"][~np.isin(world.tiles.T, tuple(mapping))] = 147
    tree.cells["sTileHeader"] = np.where(world.tiles.T != Tile.AIR, 32, 0)
    tree.cells["wall"] = np.where(
        np.isin(world.walls.T, (Wall.DUNGEON, Wall.DUNGEON_GREEN, Wall.DUNGEON_PINK)),
        7,
        np.where(world.walls.T != Wall.NONE, 2, 0),
    )
    tree.solid_types = [True] * 800
    tree.solid_top, tree.ores, tree.clouds = [False] * 800, [False] * 800, [False] * 800
    tree.clouds[189] = tree.clouds[196] = True
    tree.dungeon_walls = [False] * 400
    tree.dungeon_walls[7] = True
    tree.trace = []
    count = tree.rng.next(3)
    if count == 0 and tree.rng.next(2) == 0:
        count = 1
    completed = 0
    for _ in range(count):
        for _attempt in range(w // 2):
            x = tree.rng.next(350, w - 350)
            if abs(x - w // 2) < 200:
                continue
            y = int(world.surface[x]) - 1
            if world.tiles[y + 1, x] not in (Tile.DIRT, Tile.GRASS) or y <= 150:
                continue
            if tree.grow(x, y):
                completed += 1
                break
    wood = ((tree.cells["sTileHeader"] & 32) != 0) & (tree.cells["type"] == 191)
    leaves = ((tree.cells["sTileHeader"] & 32) != 0) & (tree.cells["type"] == 192)
    passage = tree.cells["wall"] == 244
    world.tiles[wood.T] = Tile.LIVING_WOOD
    world.tiles[leaves.T] = Tile.LEAF
    world.tiles[(passage & ((tree.cells["sTileHeader"] & 32) == 0)).T] = Tile.AIR
    world.walls[passage.T] = Wall.DIRT
    mask = (wood | leaves | passage).T
    world.liquid_amount[mask], world.liquid_kind[mask] = 0, Liquid.NONE
    for indices in components(mask, diagonal=True):
        if len(indices) < 100:
            continue
        yy, xx = np.divmod(indices, w)
        _add_clipped_marker(
            world,
            "Living tree",
            int(xx.min()),
            int(yy.min()),
            int(xx.max() - xx.min() + 1),
            int(yy.max() - yy.min() + 1),
            "Y",
        )
    world.metadata["living_tree_count"] = completed


SMALL_HANDLERS = {
    "reset": reset,
    "terrain": terrain,
    "dunes": dunes,
    "ocean_sand": ocean_sand,
    "sand_patches": sand_patches,
    "rocks_in_dirt": rocks_in_dirt,
    "dirt_in_rocks": dirt_in_rocks,
    "clay": clay,
    "beaches": beaches,
    "small_holes": small_holes,
    "dirt_caves": dirt_caves,
    "rock_caves": rock_caves,
    "ice_biome": ice_biome,
    "jungle": jungle,
    "full_desert": full_desert,
    "floating_islands": floating_islands,
    "mushroom_patches": mushroom_patches,
    "granite": granite,
    "marble": marble,
    "silt": silt,
    "shinies": shinies,
    "evil_biome": evil_biome,
    "underworld": underworld,
    "dungeon": dungeon,
    "slush": slush,
    "gems": gems,
    "shimmer": shimmer,
    "living_trees": living_trees,
    "jungle_temple": jungle_temple,
    "hives": hives,
    "buried_chests": buried_chests,
    "spider_caves": spider_caves,
    "moss": moss,
    "planting_trees": planting_trees,
    "coastal_plants": coastal_plants,
    "stalactites": stalactites,
}
