"""Original pixel renderer and media exporters for TerraExplorer worlds."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from terraexplorer.config import WorldConfig, WorldScale
from terraexplorer.model import GeneratedWorld, LayerDepths, StructureMarker
from terraexplorer.pipeline import TerraExplorerPipeline
from terraexplorer.tiles import TILE_STYLES, WALL_COLORS, Biome, Liquid, Tile, Wall

_LIQUID_COLORS = {
    Liquid.WATER: "#2e7dba",
    Liquid.LAVA: "#f05a2a",
    Liquid.HONEY: "#d9a62e",
    Liquid.SHIMMER: "#b38de5",
}
_BIOME_COLORS = {
    Biome.FOREST: "#4d9f54",
    Biome.SNOW: "#a9d9e8",
    Biome.JUNGLE: "#2f8e4a",
    Biome.DESERT: "#cfad63",
    Biome.CORRUPTION: "#7e4ca5",
    Biome.CRIMSON: "#ae3f52",
    Biome.HALLOW: "#72d5ce",
    Biome.OCEAN: "#397eb4",
    Biome.UNDERWORLD: "#a83d2d",
    Biome.MUSHROOM: "#5f67cc",
    Biome.DUNGEON: "#405d88",
    Biome.SHIMMER: "#b58be0",
}

GENERATION_MILESTONES = (
    "Reset",
    "Terrain",
    "Tunnels",
    "Rock Layer Caves",
    "Generate Ice Biome",
    "Jungle",
    "Full Desert",
    "Floating Islands",
    "Shinies",
    "Underworld",
    "Corruption",
    "Dungeon",
    "Shimmer",
    "Pyramids",
    "Living Trees",
    "Jungle Temple",
    "Hives",
    "Settle Liquids",
    "Waterfalls",
    "Life Crystals",
    "Temple",
    "Floating Island Houses",
    "Hellforge",
    "Planting Trees",
    "Final Cleanup",
    "Hardmode V Transformation",
)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    color = hex_color.lstrip("#")
    red, green, blue = (int(color[index : index + 2], 16) for index in (0, 2, 4))
    return red, green, blue


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _palette(enum_values: Iterable, colors: dict) -> np.ndarray:
    maximum = max(int(value) for value in enum_values)
    palette = np.zeros((maximum + 1, 3), dtype=np.uint8)
    for value in enum_values:
        palette[int(value)] = _rgb(colors[value])
    return palette


_TILE_PALETTE = _palette(Tile, {tile: style.color for tile, style in TILE_STYLES.items()})
_WALL_PALETTE = _palette(Wall, WALL_COLORS)

# Solid terrain blocks that cast ambient occlusion (exclude trees, plants, torches, webs).
_AO_SOLID_LUT = np.ones(256, dtype=bool)
for _non_ao in (
    Tile.AIR,
    Tile.COBWEB,
    Tile.ALTAR,
    Tile.CHEST,
    Tile.LIFE_CRYSTAL,
    Tile.POT,
    Tile.TRAP,
    Tile.CACTUS,
    Tile.TREE,
    Tile.PLATFORM,
    Tile.STALACTITE,
    Tile.FLOWER,
    Tile.VINE,
    Tile.HELLFORGE,
    Tile.GEM_TREE,
    Tile.MINECART_TRACK,
    Tile.SUNFLOWER,
    Tile.CORRUPT_THORNS,
    Tile.CRIMSON_THORNS,
    Tile.SPIKE,
    Tile.GIANT_MUSHROOM,
    Tile.ICICLE,
    Tile.BOREAL_TREE,
    Tile.PALM_TREE,
    Tile.MAHOGANY_TREE,
    Tile.EBONWOOD_TREE,
    Tile.SHADEWOOD_TREE,
    Tile.PEARLWOOD_TREE,
    Tile.TORCH,
):
    _AO_SOLID_LUT[int(_non_ao)] = False

# Sub-tile procedural pixel-art categories (100% original code-generated patterns).
(
    _CAT_SOLID,
    _CAT_EARTH,
    _CAT_STONE,
    _CAT_BRICK_EVEN,
    _CAT_BRICK_ODD,
    _CAT_ORE,
    _CAT_CRYSTAL,
    _CAT_GRASS,
    _CAT_MOSS,
    _CAT_SAND,
    _CAT_SNOW,
    _CAT_ICE,
    _CAT_TRUNK,
    _CAT_PLANK,
    _CAT_PLATFORM,
    _CAT_LEAF,
    _CAT_HIVE,
    _CAT_CLOUD,
    _CAT_WEB,
    _CAT_VINE,
    _CAT_SPEAR,
    _CAT_TORCH,
    _CAT_CHEST,
    _CAT_CACTUS,
    _CAT_MUSHROOM,
) = range(25)
_NUM_CATS = 25


def _build_tile_category_lut() -> np.ndarray:
    lut = np.full(256, _CAT_SOLID, dtype=np.uint8)
    tex_map = {
        "earth": _CAT_EARTH,
        "stone": _CAT_STONE,
        "brick": _CAT_BRICK_EVEN,
        "ore": _CAT_ORE,
        "crystal": _CAT_CRYSTAL,
        "grass": _CAT_GRASS,
        "moss": _CAT_MOSS,
        "sand": _CAT_SAND,
        "snow": _CAT_SNOW,
        "ice": _CAT_ICE,
        "wood": _CAT_TRUNK,
        "leaf": _CAT_LEAF,
        "hive": _CAT_HIVE,
        "cloud": _CAT_CLOUD,
        "web": _CAT_WEB,
    }
    for tile, style in TILE_STYLES.items():
        lut[int(tile)] = tex_map.get(style.texture, _CAT_SOLID)
    lut[int(Tile.WOOD)] = _CAT_PLANK
    lut[int(Tile.PLATFORM)] = _CAT_PLATFORM
    lut[int(Tile.VINE)] = _CAT_VINE
    lut[int(Tile.CORRUPT_THORNS)] = _CAT_VINE
    lut[int(Tile.CRIMSON_THORNS)] = _CAT_VINE
    lut[int(Tile.STALACTITE)] = _CAT_SPEAR
    lut[int(Tile.ICICLE)] = _CAT_SPEAR
    lut[int(Tile.TORCH)] = _CAT_TORCH
    lut[int(Tile.CHEST)] = _CAT_CHEST
    lut[int(Tile.CACTUS)] = _CAT_CACTUS
    lut[int(Tile.GIANT_MUSHROOM)] = _CAT_MUSHROOM
    return lut


_TILE_CAT_LUT = _build_tile_category_lut()

_GRASS_UNDERSOIL_LUT = np.zeros((256, 3), dtype=np.float32)
for _gt, _soil in (
    (Tile.GRASS, "#704d34"),
    (Tile.CORRUPT_GRASS, "#694a38"),
    (Tile.CRIMSON_GRASS, "#704839"),
    (Tile.HALLOW_GRASS, "#72503a"),
    (Tile.JUNGLE_GRASS, "#53402a"),
    (Tile.MUSHROOM_GRASS, "#4d3c2b"),
    (Tile.CORRUPT_JUNGLE_GRASS, "#513f2d"),
    (Tile.CRIMSON_JUNGLE_GRASS, "#543d2c"),
):
    _GRASS_UNDERSOIL_LUT[int(_gt)] = _rgb(_soil)

_BRICK_WALL_LUT = np.zeros(256, dtype=bool)
for _bw in (
    Wall.DUNGEON,
    Wall.DUNGEON_GREEN,
    Wall.DUNGEON_PINK,
    Wall.LIHZAHRD,
    Wall.OBSIDIAN,
    Wall.HELLSTONE,
    Wall.SKY,
    Wall.WOOD,
):
    _BRICK_WALL_LUT[int(_bw)] = True


def _build_subtile_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic 4-variant 4x4 procedural pixel-art tables.

    Returns ``(mul, add, alpha, soil_blend)`` each of shape ``(_NUM_CATS, 4, 4, 4)``.
    """
    mul = np.ones((_NUM_CATS, 4, 4, 4), dtype=np.float32)
    add = np.zeros((_NUM_CATS, 4, 4, 4), dtype=np.float32)
    alpha = np.ones((_NUM_CATS, 4, 4, 4), dtype=np.float32)
    soil_blend = np.zeros((_NUM_CATS, 4, 4, 4), dtype=np.float32)

    # 1. EARTH (Dirt, Mud, Clay): warm multi-tone soil grain + scattered dark/light pebbles.
    earth_variants = (
        (
            (1.06, 0.94, 1.14, 0.90),
            (0.84, 1.04, 0.96, 1.08),
            (0.98, 0.80, 1.10, 0.92),
            (1.12, 0.95, 0.83, 1.02),
        ),
        (
            (0.92, 1.12, 0.86, 1.04),
            (1.08, 0.94, 1.02, 0.82),
            (0.85, 1.02, 0.92, 1.15),
            (1.00, 0.88, 1.06, 0.93),
        ),
        (
            (1.02, 0.85, 1.04, 1.13),
            (0.90, 1.14, 0.84, 0.96),
            (1.08, 0.92, 1.00, 0.83),
            (0.86, 1.04, 1.12, 0.94),
        ),
        (
            (0.88, 1.02, 0.94, 1.08),
            (1.15, 0.86, 1.06, 0.92),
            (0.94, 1.08, 0.82, 1.02),
            (1.04, 0.90, 0.98, 1.14),
        ),
    )
    for v in range(4):
        mul[_CAT_EARTH, v] = earth_variants[v]

    # 2. STONE (Stone, Sandstone, Ash, Ebon/Crim/Pearlstone, Marble, Granite):
    # horizontal fractured rock strata + dark mineral fissures + bright chipped ridges.
    stone_variants = (
        (
            (1.12, 1.04, 0.96, 0.80),
            (0.92, 1.06, 1.14, 0.98),
            (0.76, 0.84, 0.94, 1.08),
            (1.04, 1.10, 0.86, 0.78),
        ),
        (
            (0.96, 1.14, 1.06, 0.90),
            (0.78, 0.82, 1.00, 1.12),
            (1.08, 1.02, 0.88, 0.78),
            (0.94, 0.80, 1.06, 1.10),
        ),
        (
            (0.82, 0.96, 1.12, 1.06),
            (1.08, 1.12, 0.92, 0.80),
            (0.98, 0.84, 0.76, 1.04),
            (1.10, 0.96, 1.04, 0.86),
        ),
        (
            (1.06, 0.82, 0.98, 1.14),
            (1.00, 0.94, 0.78, 0.88),
            (1.12, 1.06, 1.00, 0.92),
            (0.80, 1.04, 1.12, 0.90),
        ),
    )
    for v in range(4):
        mul[_CAT_STONE, v] = stone_variants[v]

    # 3. BRICK: crisp running-bond masonry with staggered mortar joints & upper bevels.
    brick_even = np.array(
        (
            (0.68, 1.14, 1.10, 1.06),
            (0.68, 1.02, 0.98, 0.94),
            (0.68, 0.94, 0.90, 0.88),
            (0.64, 0.66, 0.66, 0.66),
        ),
        dtype=np.float32,
    )
    brick_odd = np.roll(brick_even, 2, axis=1)
    for v, tint in enumerate((0.95, 1.02, 0.98, 1.05)):
        mul[_CAT_BRICK_EVEN, v] = brick_even * tint
        mul[_CAT_BRICK_ODD, v] = brick_odd * tint

    # 4. ORE: dark rocky host corners framing gleaming metallic ore nuggets.
    ore_mul = (
        (
            (0.72, 1.16, 1.24, 0.78),
            (0.82, 1.28, 1.14, 0.96),
            (1.14, 1.08, 0.74, 0.80),
            (0.74, 0.88, 1.18, 0.72),
        ),
        (
            (0.78, 0.74, 1.20, 1.12),
            (1.18, 1.26, 0.88, 0.74),
            (0.74, 1.12, 1.24, 0.94),
            (0.86, 0.72, 0.82, 1.14),
        ),
        (
            (1.14, 0.90, 0.72, 0.82),
            (0.76, 1.22, 1.28, 1.04),
            (0.80, 0.74, 1.16, 1.12),
            (1.18, 1.06, 0.74, 0.76),
        ),
        (
            (0.74, 1.18, 0.86, 0.72),
            (1.08, 0.78, 1.24, 1.16),
            (1.22, 1.14, 0.80, 0.74),
            (0.76, 0.92, 1.16, 0.82),
        ),
    )
    for v in range(4):
        arr = np.array(ore_mul[v], dtype=np.float32)
        mul[_CAT_ORE, v] = arr
        add[_CAT_ORE, v] = np.where(arr >= 1.22, 34.0, np.where(arr >= 1.14, 12.0, 0.0))

    # 5. CRYSTAL (Gems, Glow Moss, Aetherium, Life Crystal): faceted diamond sparkles.
    crys_mul = (
        (
            (0.84, 1.24, 1.12, 0.78),
            (1.18, 1.32, 0.96, 0.84),
            (0.92, 1.06, 1.22, 0.76),
            (0.76, 0.86, 0.94, 1.14),
        ),
        (
            (0.80, 0.96, 1.28, 1.08),
            (0.92, 1.22, 1.16, 0.80),
            (1.20, 1.00, 0.82, 0.88),
            (0.78, 1.14, 0.90, 0.74),
        ),
    )
    for v in range(4):
        arr = np.array(crys_mul[v % 2], dtype=np.float32)
        if v >= 2:
            arr = np.flip(arr, axis=1)
        mul[_CAT_CRYSTAL, v] = arr
        add[_CAT_CRYSTAL, v] = np.where(arr >= 1.24, 46.0, np.where(arr >= 1.14, 18.0, 0.0))

    # 6. GRASS: vibrant turf crown with jagged hanging blades over soil body!
    grass_soil_masks = (
        ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.3, 0.0), (0.7, 0.2, 0.9, 0.6), (0.95, 0.9, 1.0, 0.95)),
        ((0.0, 0.0, 0.0, 0.0), (0.3, 0.0, 0.0, 0.2), (0.9, 0.6, 0.2, 0.85), (1.0, 0.95, 0.9, 1.0)),
        (
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.25, 0.0, 0.0),
            (0.55, 0.85, 0.65, 0.25),
            (0.9, 1.0, 0.95, 0.9),
        ),
        (
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.3),
            (0.25, 0.75, 0.85, 0.9),
            (0.9, 0.95, 1.0, 0.95),
        ),
    )
    for v in range(4):
        soil_blend[_CAT_GRASS, v] = grass_soil_masks[v]
        mul[_CAT_GRASS, v] = np.array(earth_variants[v], dtype=np.float32) * np.array(
            ((1.10,), (1.04,), (0.96,), (0.90,)), dtype=np.float32
        )

    # 7. MOSS: fuzzy mossy top crust clinging to fractured stone below.
    for v in range(4):
        mul[_CAT_MOSS, v] = np.array(stone_variants[v], dtype=np.float32) * np.array(
            ((1.14,), (1.04,), (0.88,), (0.82,)), dtype=np.float32
        )
        add[_CAT_MOSS, v, 0, (v % 4)] = 14.0

    # 8. SAND (Sand, Silt, Slush, Hardened Sand): wind-rippled strata + silica glints.
    sand_variants = (
        (
            (1.06, 1.02, 0.95, 0.98),
            (0.94, 0.98, 1.08, 1.02),
            (1.02, 1.06, 0.96, 0.92),
            (0.96, 0.92, 1.00, 1.08),
        ),
        (
            (0.96, 1.06, 1.02, 0.94),
            (1.04, 1.00, 0.93, 0.98),
            (0.94, 0.98, 1.06, 1.04),
            (1.06, 1.02, 0.95, 0.92),
        ),
    )
    for v in range(4):
        arr = np.array(sand_variants[v % 2], dtype=np.float32)
        if v >= 2:
            arr = np.roll(arr, 1, axis=1)
        mul[_CAT_SAND, v] = arr
        add[_CAT_SAND, v, v % 4, (v * 3) % 4] = 12.0

    # 9. SNOW: pillowy soft winter highlights.
    for v in range(4):
        arr = np.array(
            (
                (1.04, 1.06, 1.02, 0.98),
                (1.00, 1.04, 1.06, 1.00),
                (0.94, 0.98, 1.02, 0.96),
                (0.92, 0.94, 0.98, 0.94),
            ),
            dtype=np.float32,
        )
        mul[_CAT_SNOW, v] = np.roll(arr, v, axis=1)

    # 10. ICE: crisp translucent diagonal crystalline facets.
    for v in range(4):
        arr = np.array(
            (
                (1.18, 1.00, 0.88, 0.94),
                (0.96, 1.20, 1.02, 0.88),
                (0.88, 0.98, 1.18, 1.00),
                (0.94, 0.88, 0.96, 1.16),
            ),
            dtype=np.float32,
        )
        arr = np.roll(arr, v, axis=1)
        mul[_CAT_ICE, v] = arr
        add[_CAT_ICE, v] = np.where(arr >= 1.16, 22.0, 0.0)

    # 11. TRUNK: vertical bark ridges & grain furrows.
    for v in range(4):
        bark = np.array(
            (
                (0.84, 1.10, 0.96, 0.78),
                (0.88, 1.06, 1.02, 0.76),
                (0.82, 1.12, 0.94, 0.80),
                (0.86, 1.04, 0.98, 0.76),
            ),
            dtype=np.float32,
        )
        mul[_CAT_TRUNK, v] = np.roll(bark, v % 2, axis=0)

    # 12. PLANK (Cabin Wood): horizontal timber planks with nail/seam lines.
    for v in range(4):
        plank = np.array(
            (
                (1.10, 1.06, 1.04, 1.08),
                (0.76, 0.78, 0.76, 0.78),
                (1.04, 1.08, 1.02, 0.96),
                (0.74, 0.76, 0.74, 0.76),
            ),
            dtype=np.float32,
        )
        mul[_CAT_PLANK, v] = np.roll(plank, v, axis=1)

    # 13. PLATFORM: crisp thin shelf on upper 2 rows, open backwall underneath!
    mul[_CAT_PLATFORM, :, 0, :] = 1.14
    mul[_CAT_PLATFORM, :, 1, :] = 0.82
    alpha[_CAT_PLATFORM, :, 2:, :] = 0.0

    # 14. LEAF: dappled sunlit organic foliage clusters.
    leaf_variants = (
        (
            (1.18, 1.10, 0.86, 1.04),
            (1.08, 0.74, 1.16, 0.92),
            (0.82, 1.06, 0.98, 0.72),
            (0.96, 0.78, 0.88, 1.12),
        ),
        (
            (0.88, 1.20, 1.04, 0.76),
            (1.12, 0.96, 0.74, 1.16),
            (0.78, 1.10, 1.02, 0.84),
            (1.04, 0.82, 0.72, 0.98),
        ),
    )
    for v in range(4):
        arr = np.array(leaf_variants[v % 2], dtype=np.float32)
        if v >= 2:
            arr = np.flip(arr, axis=0)
        mul[_CAT_LEAF, v] = arr

    # 15. HIVE: hexagonal honeycomb wax cells.
    hive = np.array(
        (
            (1.14, 1.12, 0.78, 1.12),
            (1.10, 0.76, 0.80, 1.10),
            (0.78, 1.14, 1.14, 0.78),
            (0.80, 1.10, 1.10, 0.76),
        ),
        dtype=np.float32,
    )
    for v in range(4):
        mul[_CAT_HIVE, v] = np.roll(hive, v, axis=1)

    # 16. CLOUD: soft billowy sunlit puff.
    cloud = np.array(
        (
            (1.06, 1.08, 1.06, 1.02),
            (1.02, 1.06, 1.04, 0.98),
            (0.96, 1.00, 0.98, 0.92),
            (0.90, 0.94, 0.92, 0.88),
        ),
        dtype=np.float32,
    )
    for v in range(4):
        mul[_CAT_CLOUD, v] = np.roll(cloud, v, axis=1)

    # 17. COBWEB: delicate silk crisscross strands showing backwall behind!
    alpha[_CAT_WEB] = 0.0
    for v in range(4):
        web_a = np.array(
            (
                (0.90, 0.00, 0.00, 0.85),
                (0.00, 0.88, 0.82, 0.00),
                (0.00, 0.82, 0.90, 0.00),
                (0.85, 0.00, 0.00, 0.88),
            ),
            dtype=np.float32,
        )
        if v % 2 == 1:
            web_a[1, 0] = web_a[2, 3] = 0.65
        alpha[_CAT_WEB, v] = web_a
        add[_CAT_WEB, v] = 16.0

    # 18. VINE / THORNS: slender hanging strand letting cavern wall peek through!
    alpha[_CAT_VINE] = 0.0
    for v in range(4):
        c0 = 1 if v % 2 == 0 else 2
        c1 = 2 if v % 2 == 0 else 1
        alpha[_CAT_VINE, v, 0:2, c0] = 0.95
        alpha[_CAT_VINE, v, 1:4, c1] = 0.95
        mul[_CAT_VINE, v, :, c0] = 1.10
        mul[_CAT_VINE, v, :, c1] = 0.86

    # 19. SPEAR (Icicle & Stalactite): tapered hanging stalactite silhouette!
    alpha[_CAT_SPEAR] = np.array(
        (
            (0.0, 0.95, 0.95, 0.0),
            (0.0, 0.95, 0.95, 0.0),
            (0.0, 0.90, 0.45, 0.0),
            (0.0, 0.85, 0.00, 0.0),
        ),
        dtype=np.float32,
    )
    mul[_CAT_SPEAR, :, :, 1] = 1.16
    mul[_CAT_SPEAR, :, :, 2] = 0.84
    add[_CAT_SPEAR, :, 0:2, 1] = 18.0

    # 20. TORCH: glowing bright flame atop a slender wooden sconce!
    alpha[_CAT_TORCH] = np.array(
        (
            (0.0, 0.95, 0.95, 0.0),
            (0.0, 1.00, 1.00, 0.0),
            (0.0, 0.90, 0.90, 0.0),
            (0.0, 0.85, 0.00, 0.0),
        ),
        dtype=np.float32,
    )
    mul[_CAT_TORCH, :, 0:2, :] = 1.25
    add[_CAT_TORCH, :, 0:2, :] = 55.0
    mul[_CAT_TORCH, :, 2:4, :] = 0.50

    # 21. CHEST: miniature golden treasure chest with metallic trim & clasp!
    alpha[_CAT_CHEST, :, 0, :] = 0.0
    mul[_CAT_CHEST, :, 1, :] = 1.16
    mul[_CAT_CHEST, :, 2, :] = 0.88
    mul[_CAT_CHEST, :, 3, :] = 0.80
    add[_CAT_CHEST, :, 2, 1:3] = 48.0

    # 22. CACTUS: ribbed desert green with pale spine glint.
    mul[_CAT_CACTUS] = np.array(
        (
            (0.84, 1.14, 0.96, 0.82),
            (0.86, 1.10, 0.92, 1.18),
            (1.16, 0.90, 1.12, 0.84),
            (0.84, 1.12, 0.94, 0.82),
        ),
        dtype=np.float32,
    )
    add[_CAT_CACTUS, :, 1, 3] = 24.0
    add[_CAT_CACTUS, :, 2, 0] = 24.0

    # 23. GIANT MUSHROOM: bioluminescent spotted cap & bright stem.
    mul[_CAT_MUSHROOM] = np.array(
        (
            (1.18, 1.04, 1.22, 1.00),
            (1.02, 1.24, 0.94, 1.16),
            (0.92, 1.08, 1.12, 0.88),
            (0.86, 1.04, 1.00, 0.84),
        ),
        dtype=np.float32,
    )
    add[_CAT_MUSHROOM, :, 0, 2] = 36.0
    add[_CAT_MUSHROOM, :, 1, 1] = 36.0

    return mul, add, alpha, soil_blend


_SUB_MUL, _SUB_ADD, _SUB_ALPHA, _SUB_SOIL = _build_subtile_tables()


def _box_blur_3x3(arr: np.ndarray) -> np.ndarray:
    """Fast 3x3 normalized box blur without edge wraparound."""
    padded = np.pad(arr, 1, mode="edge")
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) * np.float32(1.0 / 9.0)


def _cave_ambient_occlusion(tiles: np.ndarray) -> np.ndarray:
    """Vectorized 4-ring distance-from-air AO field for geological depth."""
    solid = _AO_SOLID_LUT[tiles]
    h, w = solid.shape
    if h < 3 or w < 3:
        return np.ones(solid.shape, dtype=np.float32)

    def erode4(mask: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mask)
        out[1:-1, 1:-1] = (
            mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
        )
        return out

    d1 = erode4(solid)
    d2 = erode4(d1)
    d3 = erode4(d2)
    d4 = erode4(d3)
    depth_rings = (
        d1.astype(np.float32)
        + d2.astype(np.float32)
        + d3.astype(np.float32)
        + d4.astype(np.float32)
    )
    return 1.0 - depth_rings * np.float32(0.048)


def _emissive_glow_field(world: GeneratedWorld) -> np.ndarray | None:
    """Compute soft local light halos around torches, lava, shimmer, glowing mushrooms & moss."""
    tiles = world.tiles
    liq_amt = world.liquid_amount
    liq_kind = world.liquid_kind

    warm = (
        (tiles == Tile.TORCH)
        | (tiles == Tile.HELLFORGE)
        | ((liq_kind == Liquid.LAVA) & (liq_amt > 0))
    )
    shroom = (tiles == Tile.GIANT_MUSHROOM) | (tiles == Tile.MUSHROOM_GRASS)
    shimmer = ((liq_kind == Liquid.SHIMMER) & (liq_amt > 0)) | (tiles == Tile.AETHERIUM)
    neon = (
        (tiles == Tile.MOSS_GLOW)
        | (tiles == Tile.LIFE_CRYSTAL)
        | (tiles == Tile.GEM)
        | (tiles == Tile.GEM_TREE)
    )

    total: np.ndarray | None = None
    for source_mask, rgb, strength in (
        (warm, (255.0, 152.0, 58.0), 0.24),
        (shroom, (98.0, 130.0, 255.0), 0.22),
        (shimmer, (206.0, 154.0, 255.0), 0.24),
        (neon, (88.0, 240.0, 212.0), 0.20),
    ):
        if not np.any(source_mask):
            continue
        halo = _box_blur_3x3(_box_blur_3x3(source_mask.astype(np.float32)))
        glow = np.clip(halo * strength, 0.0, 0.34)[..., None] * np.array(rgb, dtype=np.float32)
        total = glow if total is None else (total + glow)
    return total


def _subtile_upscale(
    world: GeneratedWorld,
    pixels: np.ndarray,
    bg_pixels: np.ndarray,
    scale: int,
    *,
    origin_x: int = 0,
    origin_y: int = 0,
) -> np.ndarray:
    """Render vectorized procedural 4x4 sub-tile pixel art at ``scale >= 2``."""
    height, width = world.shape
    out_h, out_w = height * scale, width * scale

    # Choose crisp sub-indices into the canonical 4x4 pattern grid.
    if scale == 2:
        sub_idx = np.array((0, 2), dtype=np.int32)
        contrast = np.float32(0.55)
    elif scale == 3:
        sub_idx = np.array((0, 1, 3), dtype=np.int32)
        contrast = np.float32(0.95)
    else:
        sub_idx = np.floor(np.linspace(0.0, 3.999, scale)).astype(np.int32)
        contrast = np.float32(1.0)

    # Upscale foreground and background canvases.
    fg = np.repeat(np.repeat(pixels, scale, axis=0), scale, axis=1)
    bg = np.repeat(np.repeat(bg_pixels, scale, axis=0), scale, axis=1)

    tiles = world.tiles
    walls = world.walls
    solid = tiles != Tile.AIR

    # 1. Subtle background wall texture (running-bond bricks for masonry walls, mottle for cave).
    wall_only = (~solid) & (walls != Wall.NONE)
    if np.any(wall_only):
        wall_scaled = np.repeat(np.repeat(wall_only, scale, axis=0), scale, axis=1)
        is_brick_wall = _BRICK_WALL_LUT[walls]
        ty_w = np.arange(height, dtype=np.uint32)[:, None] + np.uint32(origin_y)
        tx_w = np.arange(width, dtype=np.uint32)[None, :] + np.uint32(origin_x)
        w_var = ((tx_w * 374761393) ^ (ty_w * 668265263) ^ world.config.seed_value) & 3
        w_cat = np.where(
            is_brick_wall,
            np.where((ty_w & 1) == 0, _CAT_BRICK_EVEN, _CAT_BRICK_ODD),
            _CAT_STONE,
        ).astype(np.uint8)
        cat_px = np.repeat(np.repeat(w_cat, scale, axis=0), scale, axis=1)
        var_px = np.repeat(np.repeat(w_var.astype(np.uint8), scale, axis=0), scale, axis=1)
        sy = np.tile(sub_idx, height)[:, None]
        sx = np.tile(sub_idx, width)[None, :]
        w_mul = 1.0 + (_SUB_MUL[cat_px, var_px, sy, sx] - 1.0) * np.float32(0.45 * contrast)
        bg[wall_scaled] *= w_mul[wall_scaled, None]
        fg[wall_scaled] *= w_mul[wall_scaled, None]

    if not np.any(solid):
        return fg

    # 2. Foreground procedural 4x4 sub-tile textures.
    ty = np.arange(height, dtype=np.uint32)[:, None] + np.uint32(origin_y)
    tx = np.arange(width, dtype=np.uint32)[None, :] + np.uint32(origin_x)
    variant = (((tx * 73856093) ^ (ty * 19349663) ^ world.config.seed_value) & 3).astype(np.uint8)
    cat = _TILE_CAT_LUT[tiles].copy()
    # Stagger brick running-bond on odd rows.
    odd_rows = (ty & 1) == 1
    cat[(cat == _CAT_BRICK_EVEN) & odd_rows] = _CAT_BRICK_ODD

    solid_px = np.repeat(np.repeat(solid, scale, axis=0), scale, axis=1)
    cat_px = np.repeat(np.repeat(cat, scale, axis=0), scale, axis=1)
    var_px = np.repeat(np.repeat(variant, scale, axis=0), scale, axis=1)
    sy = np.tile(sub_idx, height)[:, None]
    sx = np.tile(sub_idx, width)[None, :]

    mul_px = 1.0 + (_SUB_MUL[cat_px, var_px, sy, sx] - 1.0) * contrast
    add_px = _SUB_ADD[cat_px, var_px, sy, sx] * contrast
    alpha_px = _SUB_ALPHA[cat_px, var_px, sy, sx]
    soil_px = _SUB_SOIL[cat_px, var_px, sy, sx]

    # Grass turf overhang: blend lower sub-rows of surface grass into rich soil/mud below!
    grass_mask = (cat == _CAT_GRASS) & (np.roll(tiles == Tile.AIR, 1, axis=0))
    if np.any(grass_mask):
        grass_px = np.repeat(np.repeat(grass_mask, scale, axis=0), scale, axis=1) & (soil_px > 0.0)
        if np.any(grass_px):
            soil_rgb_tile = _GRASS_UNDERSOIL_LUT[tiles]
            soil_rgb_px = np.repeat(np.repeat(soil_rgb_tile, scale, axis=0), scale, axis=1)
            w_soil = soil_px[grass_px, None]
            fg[grass_px] = fg[grass_px] * (1.0 - w_soil) + soil_rgb_px[grass_px] * w_soil

    fg[solid_px] = fg[solid_px] * mul_px[solid_px, None] + add_px[solid_px, None]

    # Composite transparent sub-pixel silhouettes (webs, vines, torches, icicles, platforms).
    partial = solid_px & (alpha_px < 0.99)
    if np.any(partial):
        a = alpha_px[partial, None]
        fg[partial] = fg[partial] * a + bg[partial] * (1.0 - a)

    return fg.reshape((out_h, out_w, 3))


def _render_base_image(
    world: GeneratedWorld,
    scale: int,
    *,
    biome_overlay: bool,
    material_texture: bool,
    desaturate_base: bool,
    origin_x: int = 0,
    origin_y: int = 0,
    full_height: int | None = None,
) -> Image.Image:
    height, width = world.shape
    total_height = height if full_height is None else full_height
    y = (np.arange(height, dtype=np.float32) + float(origin_y))[:, None]

    # Depth-aware background: twilight sky above surface, dark slate underground,
    # warm volcanic gloom in the Underworld (works cleanly on cropped sub-regions too!).
    surf_y = float(world.layers.world_surface)
    uw_y = float(world.layers.underworld)
    sky_top = np.array(_rgb("#0a1120"), dtype=np.float32)
    sky_horizon = np.array(_rgb("#243652"), dtype=np.float32)
    cave_dark = np.array(_rgb("#121825"), dtype=np.float32)
    hell_dark = np.array(_rgb("#211218"), dtype=np.float32)

    sky_span = max(40.0, surf_y)
    sky_t = np.clip(y / sky_span, 0.0, 1.0)
    sky_col = sky_top * (1.0 - sky_t[..., None]) + sky_horizon * sky_t[..., None]
    underground_t = np.clip((y - surf_y) / 36.0, 0.0, 1.0)
    bg_col = sky_col * (1.0 - underground_t[..., None]) + cave_dark * underground_t[..., None]
    hell_t = np.clip((y - uw_y) / 48.0, 0.0, 1.0)
    bg_col = bg_col * (1.0 - hell_t[..., None]) + hell_dark * hell_t[..., None]
    bg_pixels = np.repeat(bg_col, width, axis=1)

    wall_mask = (world.tiles == Tile.AIR) & (world.walls != Wall.NONE)
    wall_pixels = _WALL_PALETTE[world.walls].astype(np.float32)
    bg_pixels[wall_mask] = wall_pixels[wall_mask] * 0.70
    pixels = bg_pixels.copy()

    solid = world.tiles != Tile.AIR
    tile_pixels = _TILE_PALETTE[world.tiles].astype(np.float32)

    # Depth lighting + morphological Cave Ambient Occlusion.
    rel_depth = np.clip((y - max(0.0, surf_y - 120.0)) / max(1.0, float(total_height)), 0.0, 1.0)
    lighting = 1.0 - rel_depth * 0.16
    local_uw = int(uw_y) - origin_y
    if local_uw < height:
        lighting[max(0, local_uw) :] = 0.94
    ao = _cave_ambient_occlusion(world.tiles)

    # Subtle per-tile tonal variation (helps break uniform areas even at scale=1).
    if material_texture:
        yy = np.arange(height, dtype=np.uint32)[:, None] + np.uint32(origin_y)
        xx = np.arange(width, dtype=np.uint32)[None, :] + np.uint32(origin_x)
        noise = ((xx * 73856093) ^ (yy * 19349663) ^ world.config.seed_value) & 15
        tile_var = 0.93 + noise.astype(np.float32) / 115.0
        shaded = tile_pixels * (tile_var * ao * lighting)[..., None]
    else:
        shaded = tile_pixels * (ao * lighting)[..., None]
    pixels[solid] = shaded[solid]

    # Directional 4-neighbor bevels give immediate tactile relief without sprites.
    air = ~solid
    top_edge = solid & np.roll(air, 1, axis=0)
    top_edge[0] = False
    bottom_edge = solid & np.roll(air, -1, axis=0)
    bottom_edge[-1] = False
    left_edge = solid & np.roll(air, 1, axis=1)
    left_edge[:, 0] = False
    right_edge = solid & np.roll(air, -1, axis=1)
    right_edge[:, -1] = False
    pixels[top_edge] = np.minimum(255.0, pixels[top_edge] * 1.15 + 6.0)
    pixels[bottom_edge] *= 0.78
    pixels[left_edge] = np.minimum(255.0, pixels[left_edge] * 1.05)
    pixels[right_edge] *= 0.93

    liquid_mask = (world.liquid_amount > 0) & (world.tiles == Tile.AIR)
    for liquid, color in _LIQUID_COLORS.items():
        mask = liquid_mask & (world.liquid_kind == liquid)
        if not np.any(mask):
            continue
        alpha = (world.liquid_amount[mask].astype(np.float32) / 255.0)[:, None] * 0.80
        liquid_rgb = np.array(_rgb(color), dtype=np.float32)
        pixels[mask] = pixels[mask] * (1.0 - alpha) + liquid_rgb * alpha
        bg_pixels[mask] = pixels[mask]

    # Subtle emissive glow around torches, lava, shimmer, glowing mushrooms, and glow moss.
    glow_field = _emissive_glow_field(world)
    if glow_field is not None:
        pixels += glow_field
        bg_pixels += glow_field

    if biome_overlay:
        overlay = np.zeros_like(pixels)
        overlay_mask = np.zeros(world.shape, dtype=bool)
        occupied_or_water = (
            (world.tiles != Tile.AIR) | (world.walls != Wall.NONE) | (world.liquid_amount > 0)
        )
        for biome, color in _BIOME_COLORS.items():
            mask = (world.biomes == biome) & occupied_or_water
            overlay[mask] = _rgb(color)
            overlay_mask |= mask
        pixels[overlay_mask] = pixels[overlay_mask] * 0.78 + overlay[overlay_mask] * 0.22

    if desaturate_base:
        luma = (pixels[:, :, 0] * 0.299 + pixels[:, :, 1] * 0.587 + pixels[:, :, 2] * 0.114)[
            ..., None
        ]
        slate = np.array([15.0, 22.0, 34.0], dtype=np.float32)
        pixels = luma * 0.48 + slate * 0.52

    # Procedural 4x4 sub-tile pixel art when zoomed in (scale >= 2 and texture enabled).
    if (
        scale >= 2
        and material_texture
        and not desaturate_base
        and (width * scale * height * scale) <= 12_000_000
    ):
        scaled_pixels = _subtile_upscale(
            world,
            pixels,
            bg_pixels,
            scale,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        return Image.fromarray(np.clip(scaled_pixels, 0, 255).astype(np.uint8), mode="RGB")

    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
    if scale != 1:
        image = image.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    return image


def render_world(
    world: GeneratedWorld,
    scale: int = 4,
    *,
    biome_overlay: bool = False,
    layer_lines: bool = False,
    markers: bool = True,
    material_texture: bool = True,
    desaturate_base: bool = False,
) -> Image.Image:
    """Render an original sprite-free pixel map with cave AO and sub-tile pixel art."""

    image = _render_base_image(
        world,
        scale,
        biome_overlay=biome_overlay,
        material_texture=material_texture,
        desaturate_base=desaturate_base,
    )

    draw = ImageDraw.Draw(image)
    if layer_lines:
        for layer_y, color in (
            (world.layers.world_surface, "#6ed7e8"),
            (world.layers.rock_layer, "#e4b85c"),
            (world.layers.underworld, "#ef6262"),
        ):
            sy = int(layer_y * scale)
            for start in range(0, image.width, max(4, scale * 3)):
                draw.line(
                    (start, sy, start + max(1, scale), sy), fill=color, width=max(1, scale // 2)
                )

    if markers:
        for marker in world.structures:
            _draw_marker(draw, marker, scale)
    return image


def render_region(
    world: GeneratedWorld,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    scale: int = 4,
    *,
    biome_overlay: bool = False,
    layer_lines: bool = False,
    markers: bool = True,
    material_texture: bool = True,
) -> Image.Image:
    """Render a seamless zoomed sub-region with world-locked 4x4 sub-tile pixel art."""

    height, width = world.shape
    rx0 = max(0, min(width - 1, int(x0)))
    rx1 = max(rx0 + 1, min(width, int(x1)))
    ry0 = max(0, min(height - 1, int(y0)))
    ry1 = max(ry0 + 1, min(height, int(y1)))

    # 5-tile halo prevents Cave AO, bevel, and glow seams at viewport borders.
    pad = 5
    px0 = max(0, rx0 - pad)
    px1 = min(width, rx1 + pad)
    py0 = max(0, ry0 - pad)
    py1 = min(height, ry1 + pad)

    sub_world = GeneratedWorld(
        config=world.config,
        tiles=world.tiles[py0:py1, px0:px1],
        walls=world.walls[py0:py1, px0:px1],
        liquid_amount=world.liquid_amount[py0:py1, px0:px1],
        liquid_kind=world.liquid_kind[py0:py1, px0:px1],
        biomes=world.biomes[py0:py1, px0:px1],
        surface=world.surface[px0:px1],
        layers=world.layers,
        metadata=world.metadata,
        structures=[],
        pass_results=[],
    )
    padded = _render_base_image(
        sub_world,
        scale,
        biome_overlay=biome_overlay,
        material_texture=material_texture,
        desaturate_base=False,
        origin_x=px0,
        origin_y=py0,
        full_height=height,
    )
    crop_box = (
        (rx0 - px0) * scale,
        (ry0 - py0) * scale,
        (rx1 - px0) * scale,
        (ry1 - py0) * scale,
    )
    image = padded.crop(crop_box)

    draw = ImageDraw.Draw(image)
    if layer_lines:
        for layer_y, color in (
            (world.layers.world_surface, "#6ed7e8"),
            (world.layers.rock_layer, "#e4b85c"),
            (world.layers.underworld, "#ef6262"),
        ):
            if ry0 <= layer_y < ry1:
                sy = int((layer_y - ry0) * scale)
                for start in range(0, image.width, max(4, scale * 3)):
                    draw.line(
                        (start, sy, start + max(1, scale), sy),
                        fill=color,
                        width=max(1, scale // 2),
                    )

    if markers:
        margin = 10
        for marker in world.structures:
            cx = marker.x + marker.width / 2
            cy = marker.y + marker.height / 2
            if rx0 - margin <= cx <= rx1 + margin and ry0 - margin <= cy <= ry1 + margin:
                shifted = StructureMarker(
                    marker.kind,
                    marker.x - rx0,
                    marker.y - ry0,
                    marker.width,
                    marker.height,
                    marker.symbol,
                )
                _draw_marker(draw, shifted, scale)
    return image


def render_overview(
    world: GeneratedWorld,
    max_width: int = 1400,
    *,
    biome_overlay: bool = False,
    layer_lines: bool = False,
    markers: bool = True,
) -> Image.Image:
    """Fast true-aspect panoramic overview for minimaps and Small evolution frames."""

    height, width = world.shape
    stride = max(1, width // max(1, max_width))
    if stride == 1:
        scale = 2 if width <= 400 else 1
        return render_world(
            world,
            scale,
            biome_overlay=biome_overlay,
            layer_lines=layer_lines,
            markers=markers,
            material_texture=False,
        )

    sub_layers = LayerDepths(
        world_surface=world.layers.world_surface // stride,
        rock_layer=world.layers.rock_layer // stride,
        underworld=world.layers.underworld // stride,
    )
    sub_markers = [
        StructureMarker(
            marker.kind,
            marker.x // stride,
            marker.y // stride,
            max(1, marker.width // stride),
            max(1, marker.height // stride),
            marker.symbol,
        )
        for marker in world.structures
    ]
    sub_world = GeneratedWorld(
        config=world.config,
        tiles=world.tiles[::stride, ::stride],
        walls=world.walls[::stride, ::stride],
        liquid_amount=world.liquid_amount[::stride, ::stride],
        liquid_kind=world.liquid_kind[::stride, ::stride],
        biomes=world.biomes[::stride, ::stride],
        surface=(world.surface[::stride] // stride).astype(np.int16),
        layers=sub_layers,
        metadata=world.metadata,
        structures=sub_markers,
        pass_results=[],
    )
    return render_world(
        sub_world,
        1,
        biome_overlay=biome_overlay,
        layer_lines=layer_lines,
        markers=markers,
        material_texture=False,
    )


def _draw_marker(draw: ImageDraw.ImageDraw, marker: StructureMarker, scale: int) -> None:
    center_x = round((marker.x + marker.width / 2) * scale)
    center_y = round((marker.y + marker.height / 2) * scale)
    radius = max(3, scale * 2)
    colors = {
        "Dungeon": "#6ea3e2",
        "Living tree": "#71c16b",
        "Spawn": "#f4d06f",
        "Aether": "#c9a0ef",
        "Jungle temple": "#e0a85a",
        "Floating island": "#9bc6e5",
        "Pyramid": "#e1ba6e",
        "Underground cabin": "#c89b6b",
        "Ruined house": "#f08a4b",
        "Spider cave": "#cf7f9c",
        "Gem cave": "#67e0d2",
    }
    color = colors.get(marker.kind, "#f0f4ff")
    outline = "#111827"
    draw.ellipse(
        (center_x - radius, center_y - radius, center_x + radius, center_y + radius),
        fill=outline,
        outline=color,
        width=max(1, scale // 2),
    )
    # Each symbol is a small original geometric glyph, readable without fonts.
    if marker.kind == "Living tree":
        draw.line(
            (center_x, center_y - radius + 2, center_x, center_y + radius - 2),
            fill=color,
            width=max(1, scale // 2),
        )
        draw.line(
            (center_x, center_y, center_x - radius + 2, center_y - radius // 2), fill=color, width=1
        )
        draw.line(
            (center_x, center_y, center_x + radius - 2, center_y - radius // 2), fill=color, width=1
        )
        draw.line(
            (center_x, center_y + radius // 2, center_x - radius + 2, center_y + radius - 1),
            fill=color,
            width=1,
        )
        draw.line(
            (center_x, center_y + radius // 2, center_x + radius - 2, center_y + radius - 1),
            fill=color,
            width=1,
        )
    elif marker.kind == "Dungeon":
        draw.rectangle(
            (
                center_x - radius // 2,
                center_y - radius // 2,
                center_x + radius // 2,
                center_y + radius // 2,
            ),
            outline=color,
            width=1,
        )
        draw.line((center_x, center_y - radius // 2, center_x, center_y + radius // 2), fill=color)
        draw.line((center_x - radius // 2, center_y, center_x + radius // 2, center_y), fill=color)
    elif marker.kind == "Spawn":
        draw.polygon(
            (
                (center_x - radius + 2, center_y),
                (center_x, center_y - radius + 2),
                (center_x + radius - 2, center_y),
            ),
            outline=color,
        )
        draw.rectangle(
            (center_x - radius // 2, center_y, center_x + radius // 2, center_y + radius - 2),
            outline=color,
        )
    else:
        draw.line((center_x - radius + 2, center_y, center_x + radius - 2, center_y), fill=color)
        draw.line((center_x, center_y - radius + 2, center_x, center_y + radius - 2), fill=color)


def add_title_bar(image: Image.Image, title: str, subtitle: str = "") -> Image.Image:
    height = 56 if subtitle else 38
    canvas = Image.new("RGB", (image.width, image.height + height), _rgb("#0b1220"))
    canvas.paste(image, (0, height))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(18, bold=True)
    title_width = draw.textlength(title, font=title_font)
    draw.text(((image.width - title_width) / 2, 6), title, fill="#e7edf7", font=title_font)
    if subtitle:
        subtitle_font = _font(12)
        subtitle_width = draw.textlength(subtitle, font=subtitle_font)
        draw.text(
            ((image.width - subtitle_width) / 2, 30),
            subtitle,
            fill="#9fb0c9",
            font=subtitle_font,
        )
    return canvas


def save_png(world: GeneratedWorld, path: str | Path, scale: int = 4, **render_options) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    render_world(world, scale, **render_options).save(destination, optimize=True)
    return destination


def save_generation_gif(
    config: WorldConfig,
    path: str | Path,
    *,
    scale: int = 4,
    duration_ms: int = 420,
    small_width: int = 1050,
) -> Path:
    """Run the pipeline once and capture visually meaningful milestones.

    Supports both Preview and Small scales without silently switching scale;
    Small worlds preserve their native 3.5:1 aspect ratio.
    """

    milestones = set(GENERATION_MILESTONES)
    if not config.hardmode:
        milestones.remove("Hardmode V Transformation")
    frames: list[Image.Image] = []

    def capture(spec, world: GeneratedWorld) -> None:
        if spec.name not in milestones:
            return
        if config.scale is WorldScale.SMALL:
            render_height = max(1, round(small_width * world.shape[0] / world.shape[1]))
            image = render_world(
                world,
                1,
                markers=False,
                material_texture=False,
            ).resize((small_width, render_height), Image.Resampling.NEAREST)
        else:
            image = render_world(world, scale, markers=True)
        frames.append(
            add_title_bar(
                image,
                spec.name,
                spec.phase.value,
            )
        )

    TerraExplorerPipeline().generate(config, snapshot=capture)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=[duration_ms] * (len(frames) - 1) + [2000],
        loop=0,
        optimize=True,
        disposal=2,
    )
    return destination


def save_npz(world: GeneratedWorld, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        tiles=world.tiles,
        walls=world.walls,
        liquid_amount=world.liquid_amount,
        liquid_kind=world.liquid_kind,
        biomes=world.biomes,
        surface=world.surface,
        metadata=json.dumps(world.metadata, default=str),
    )
    return destination


def summary_json(world: GeneratedWorld) -> str:
    payload = {
        "size": {"width": world.shape[1], "height": world.shape[0]},
        "memory_bytes": world.memory_bytes,
        "metadata": world.metadata,
        "structures": [
            {
                "kind": marker.kind,
                "x": marker.x,
                "y": marker.y,
                "width": marker.width,
                "height": marker.height,
                "symbol": marker.symbol,
            }
            for marker in world.structures
        ],
        "passes": [
            {
                "index": result.index,
                "name": result.name,
                "phase": result.phase,
                "fidelity": result.fidelity,
                "elapsed_ms": round(result.elapsed_ms, 3),
                "note": result.note,
            }
            for result in world.pass_results
        ],
    }
    return json.dumps(payload, indent=2, default=str)
