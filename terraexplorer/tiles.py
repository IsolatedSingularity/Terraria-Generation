"""Canonical TerraExplorer tile, wall, liquid, and biome registries.

IDs in this module are simulation IDs, not Terraria's proprietary internal
IDs. Keeping one registry eliminates conflicting meanings while supporting
distinct biome-converted materials (sand, hardened sand, sandstone, ice,
jungle grass, thorns, and dungeon brick styles) observed in Terraria 1.4.5.7.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Tile(IntEnum):
    AIR = 0
    DIRT = 1
    STONE = 2
    GRASS = 3
    SAND = 4
    ASH = 5
    HELLSTONE = 6
    MUD = 7
    SNOW = 8
    ICE = 9
    CLAY = 10
    SILT = 11
    HARDENED_SAND = 12
    SANDSTONE = 13
    JUNGLE_GRASS = 14
    MUSHROOM_GRASS = 15
    EBONSTONE = 16
    CRIMSTONE = 17
    PEARLSTONE = 18
    CORRUPT_GRASS = 19
    CRIMSON_GRASS = 20
    HALLOW_GRASS = 21
    COPPER = 22
    TIN = 23
    IRON = 24
    LEAD = 25
    SILVER = 26
    TUNGSTEN = 27
    GOLD = 28
    PLATINUM = 29
    DUNGEON_BRICK = 30
    LIVING_WOOD = 31
    LEAF = 32
    COBWEB = 33
    MARBLE = 34
    GRANITE = 35
    HIVE = 36
    ALTAR = 37
    CHEST = 38
    LIFE_CRYSTAL = 39
    POT = 40
    TRAP = 41
    GEM = 42
    CACTUS = 43
    TREE = 44
    PLATFORM = 45
    LIHZAHRD_BRICK = 46
    PYRAMID_BRICK = 47
    STALACTITE = 48
    FLOWER = 49
    VINE = 50
    SKY_BRICK = 51
    OBSIDIAN_BRICK = 52
    HELLFORGE = 53
    CLOUD = 54
    RAIN_CLOUD = 55
    METEORITE = 56
    OBSIDIAN = 57
    HONEY_BLOCK = 58
    CRISPY_HONEY_BLOCK = 59
    AETHERIUM = 60
    GEM_TREE = 61
    HELLSTONE_BRICK = 62
    CHLOROPHYTE = 63
    MINECART_TRACK = 64
    SUNFLOWER = 65
    EBONSAND = 66
    CRIMSAND = 67
    PEARLSAND = 68
    CORRUPT_HARDENED_SAND = 69
    CRIMSON_HARDENED_SAND = 70
    HALLOW_HARDENED_SAND = 71
    CORRUPT_SANDSTONE = 72
    CRIMSON_SANDSTONE = 73
    HALLOW_SANDSTONE = 74
    PURPLE_ICE = 75
    RED_ICE = 76
    PINK_ICE = 77
    CORRUPT_JUNGLE_GRASS = 78
    CRIMSON_JUNGLE_GRASS = 79
    CORRUPT_THORNS = 80
    CRIMSON_THORNS = 81
    DUNGEON_BRICK_GREEN = 82
    DUNGEON_BRICK_PINK = 83
    CRACKED_DUNGEON_BRICK = 84
    SPIKE = 85
    WOOD = 86
    GIANT_MUSHROOM = 87
    SLUSH = 88
    MOSS_GREEN = 89
    MOSS_BLUE = 90
    MOSS_RED = 91
    MOSS_PURPLE = 92
    MOSS_GLOW = 93
    ICICLE = 94
    BOREAL_TREE = 95
    BOREAL_LEAF = 96
    PALM_TREE = 97
    PALM_LEAF = 98
    MAHOGANY_TREE = 99
    MAHOGANY_LEAF = 100
    EBONWOOD_TREE = 101
    EBONWOOD_LEAF = 102
    SHADEWOOD_TREE = 103
    SHADEWOOD_LEAF = 104
    PEARLWOOD_TREE = 105
    PEARLWOOD_LEAF = 106
    TORCH = 107


class Wall(IntEnum):
    NONE = 0
    DIRT = 1
    STONE = 2
    DUNGEON = 3
    JUNGLE = 4
    SANDSTONE = 5
    MUSHROOM = 6
    SPIDER = 7
    HIVE = 8
    LIHZAHRD = 9
    SKY = 10
    OBSIDIAN = 11
    HELLSTONE = 12
    DUNGEON_GREEN = 13
    DUNGEON_PINK = 14
    WOOD = 15
    CLOUD = 16


class Liquid(IntEnum):
    NONE = 0
    WATER = 1
    LAVA = 2
    HONEY = 3
    SHIMMER = 4


class Biome(IntEnum):
    SKY = 0
    FOREST = 1
    SNOW = 2
    JUNGLE = 3
    DESERT = 4
    CORRUPTION = 5
    CRIMSON = 6
    HALLOW = 7
    OCEAN = 8
    UNDERWORLD = 9
    MUSHROOM = 10
    DUNGEON = 11
    SHIMMER = 12


@dataclass(frozen=True, slots=True)
class TileStyle:
    name: str
    color: str
    texture: str = "solid"


TILE_STYLES: dict[Tile, TileStyle] = {
    Tile.AIR: TileStyle("Air", "#111827"),
    Tile.DIRT: TileStyle("Dirt", "#765037", "earth"),
    Tile.STONE: TileStyle("Stone", "#6f7680", "stone"),
    Tile.GRASS: TileStyle("Forest grass", "#58a84f", "grass"),
    Tile.SAND: TileStyle("Sand", "#d8bd75", "sand"),
    Tile.ASH: TileStyle("Ash", "#48404c", "stone"),
    Tile.HELLSTONE: TileStyle("Hellstone", "#cb4b36", "ore"),
    Tile.MUD: TileStyle("Mud", "#59452e", "earth"),
    Tile.SNOW: TileStyle("Snow", "#dbe9f4", "snow"),
    Tile.ICE: TileStyle("Ice", "#82c7dc", "ice"),
    Tile.CLAY: TileStyle("Clay", "#ae6c54", "earth"),
    Tile.SILT: TileStyle("Silt", "#80705f", "sand"),
    Tile.HARDENED_SAND: TileStyle("Hardened sand", "#bb945d", "sand"),
    Tile.SANDSTONE: TileStyle("Sandstone", "#9f7548", "stone"),
    Tile.JUNGLE_GRASS: TileStyle("Jungle grass", "#3f9b4f", "grass"),
    Tile.MUSHROOM_GRASS: TileStyle("Mushroom grass", "#5964d8", "grass"),
    Tile.EBONSTONE: TileStyle("Ebonstone", "#67428d", "stone"),
    Tile.CRIMSTONE: TileStyle("Crimstone", "#9b354b", "stone"),
    Tile.PEARLSTONE: TileStyle("Pearlstone", "#d594c8", "stone"),
    Tile.CORRUPT_GRASS: TileStyle("Corrupt grass", "#8b4fb0", "grass"),
    Tile.CRIMSON_GRASS: TileStyle("Crimson grass", "#cc4352", "grass"),
    Tile.HALLOW_GRASS: TileStyle("Hallow grass", "#78d5ce", "grass"),
    Tile.COPPER: TileStyle("Copper", "#c27645", "ore"),
    Tile.TIN: TileStyle("Tin", "#b8c2c9", "ore"),
    Tile.IRON: TileStyle("Iron", "#a99c91", "ore"),
    Tile.LEAD: TileStyle("Lead", "#65747e", "ore"),
    Tile.SILVER: TileStyle("Silver", "#d6d9df", "ore"),
    Tile.TUNGSTEN: TileStyle("Tungsten", "#7fa45c", "ore"),
    Tile.GOLD: TileStyle("Gold", "#e5b844", "ore"),
    Tile.PLATINUM: TileStyle("Platinum", "#d8e5e3", "ore"),
    Tile.DUNGEON_BRICK: TileStyle("Blue dungeon brick", "#3e5f8d", "brick"),
    Tile.LIVING_WOOD: TileStyle("Living wood", "#70452f", "wood"),
    Tile.LEAF: TileStyle("Leaf", "#3d873f", "leaf"),
    Tile.COBWEB: TileStyle("Cobweb", "#c7ced9", "web"),
    Tile.MARBLE: TileStyle("Marble", "#c9c4bc", "stone"),
    Tile.GRANITE: TileStyle("Granite", "#35415f", "stone"),
    Tile.HIVE: TileStyle("Hive", "#bc7d33", "hive"),
    Tile.ALTAR: TileStyle("Altar", "#9b4ea3", "symbol"),
    Tile.CHEST: TileStyle("Chest", "#d9a82e", "symbol"),
    Tile.LIFE_CRYSTAL: TileStyle("Life crystal", "#f06292", "crystal"),
    Tile.POT: TileStyle("Pot", "#b86f50", "symbol"),
    Tile.TRAP: TileStyle("Trap", "#b44343", "symbol"),
    Tile.GEM: TileStyle("Gem", "#62d6c7", "crystal"),
    Tile.CACTUS: TileStyle("Cactus", "#4a9849", "plant"),
    Tile.TREE: TileStyle("Tree", "#6b412b", "wood"),
    Tile.PLATFORM: TileStyle("Platform", "#9b6d43", "wood"),
    Tile.LIHZAHRD_BRICK: TileStyle("Lihzahrd brick", "#9d6f37", "brick"),
    Tile.PYRAMID_BRICK: TileStyle("Pyramid brick", "#b48a51", "brick"),
    Tile.STALACTITE: TileStyle("Stalactite", "#9ba0a7", "stone"),
    Tile.FLOWER: TileStyle("Flower", "#f0cc59", "plant"),
    Tile.VINE: TileStyle("Vine", "#4a9b45", "plant"),
    Tile.SKY_BRICK: TileStyle("Sky brick", "#c8d7cf", "brick"),
    Tile.OBSIDIAN_BRICK: TileStyle("Obsidian brick", "#3d314c", "brick"),
    Tile.HELLFORGE: TileStyle("Hellforge", "#f18a36", "symbol"),
    Tile.CLOUD: TileStyle("Cloud", "#e8edf2", "cloud"),
    Tile.RAIN_CLOUD: TileStyle("Rain cloud", "#91a4b5", "cloud"),
    Tile.METEORITE: TileStyle("Meteorite", "#77546f", "ore"),
    Tile.OBSIDIAN: TileStyle("Obsidian", "#2f2943", "stone"),
    Tile.HONEY_BLOCK: TileStyle("Honey block", "#d7a434", "solid"),
    Tile.CRISPY_HONEY_BLOCK: TileStyle("Crispy honey block", "#b9682f", "solid"),
    Tile.AETHERIUM: TileStyle("Aetherium", "#9777bd", "crystal"),
    Tile.GEM_TREE: TileStyle("Gem tree", "#62d6c7", "crystal"),
    Tile.HELLSTONE_BRICK: TileStyle("Hellstone brick", "#8f3e37", "brick"),
    Tile.CHLOROPHYTE: TileStyle("Chlorophyte", "#60b84f", "ore"),
    Tile.MINECART_TRACK: TileStyle("Minecart track", "#b58a59", "metal"),
    Tile.SUNFLOWER: TileStyle("Sunflower", "#f2cf45", "plant"),
    Tile.EBONSAND: TileStyle("Ebonsand", "#7e6799", "sand"),
    Tile.CRIMSAND: TileStyle("Crimsand", "#b0535d", "sand"),
    Tile.PEARLSAND: TileStyle("Pearlsand", "#e6d3de", "sand"),
    Tile.CORRUPT_HARDENED_SAND: TileStyle("Corrupt hardened sand", "#684f82", "sand"),
    Tile.CRIMSON_HARDENED_SAND: TileStyle("Crimson hardened sand", "#943f4d", "sand"),
    Tile.HALLOW_HARDENED_SAND: TileStyle("Hallow hardened sand", "#cfa1be", "sand"),
    Tile.CORRUPT_SANDSTONE: TileStyle("Corrupt sandstone", "#543d6b", "stone"),
    Tile.CRIMSON_SANDSTONE: TileStyle("Crimson sandstone", "#7c303e", "stone"),
    Tile.HALLOW_SANDSTONE: TileStyle("Hallow sandstone", "#b380a3", "stone"),
    Tile.PURPLE_ICE: TileStyle("Purple ice", "#8f6dc4", "ice"),
    Tile.RED_ICE: TileStyle("Red ice", "#c95f75", "ice"),
    Tile.PINK_ICE: TileStyle("Pink ice", "#e394c8", "ice"),
    Tile.CORRUPT_JUNGLE_GRASS: TileStyle("Corrupt jungle grass", "#734a99", "grass"),
    Tile.CRIMSON_JUNGLE_GRASS: TileStyle("Crimson jungle grass", "#b83e4e", "grass"),
    Tile.CORRUPT_THORNS: TileStyle("Corrupt thorns", "#6d428a", "plant"),
    Tile.CRIMSON_THORNS: TileStyle("Crimson thorns", "#ab3848", "plant"),
    Tile.DUNGEON_BRICK_GREEN: TileStyle("Green dungeon brick", "#3f7359", "brick"),
    Tile.DUNGEON_BRICK_PINK: TileStyle("Pink dungeon brick", "#8a4c78", "brick"),
    Tile.CRACKED_DUNGEON_BRICK: TileStyle("Cracked dungeon brick", "#2c4161", "brick"),
    Tile.SPIKE: TileStyle("Dungeon spike", "#9aa5b5", "metal"),
    Tile.WOOD: TileStyle("Wood", "#8b603b", "wood"),
    Tile.GIANT_MUSHROOM: TileStyle("Giant glowing mushroom", "#5670eb", "plant"),
    Tile.SLUSH: TileStyle("Slush", "#7a9fb8", "sand"),
    Tile.MOSS_GREEN: TileStyle("Green moss stone", "#4e9e68", "moss"),
    Tile.MOSS_BLUE: TileStyle("Blue moss stone", "#4a8ec2", "moss"),
    Tile.MOSS_RED: TileStyle("Red moss stone", "#b85060", "moss"),
    Tile.MOSS_PURPLE: TileStyle("Purple moss stone", "#8b5ac2", "moss"),
    Tile.MOSS_GLOW: TileStyle("Glowing neon moss", "#52e6c8", "crystal"),
    Tile.ICICLE: TileStyle("Icicle", "#aee8f5", "ice"),
    Tile.BOREAL_TREE: TileStyle("Boreal wood", "#6e5645", "wood"),
    Tile.BOREAL_LEAF: TileStyle("Boreal foliage", "#427368", "leaf"),
    Tile.PALM_TREE: TileStyle("Palm wood", "#a87e48", "wood"),
    Tile.PALM_LEAF: TileStyle("Palm frond", "#64a145", "leaf"),
    Tile.MAHOGANY_TREE: TileStyle("Rich mahogany", "#855246", "wood"),
    Tile.MAHOGANY_LEAF: TileStyle("Jungle canopy", "#308a44", "leaf"),
    Tile.EBONWOOD_TREE: TileStyle("Ebonwood", "#5e5370", "wood"),
    Tile.EBONWOOD_LEAF: TileStyle("Corrupt canopy", "#734a96", "leaf"),
    Tile.SHADEWOOD_TREE: TileStyle("Shadewood", "#6b434d", "wood"),
    Tile.SHADEWOOD_LEAF: TileStyle("Crimson canopy", "#b53b4a", "leaf"),
    Tile.PEARLWOOD_TREE: TileStyle("Pearlwood", "#baa289", "wood"),
    Tile.PEARLWOOD_LEAF: TileStyle("Hallow canopy", "#72d4cc", "leaf"),
    Tile.TORCH: TileStyle("Torch", "#ffd166", "symbol"),
}

WALL_COLORS: dict[Wall, str] = {
    Wall.NONE: "#111827",
    Wall.DIRT: "#44362f",
    Wall.STONE: "#3e424b",
    Wall.DUNGEON: "#263a5b",
    Wall.JUNGLE: "#273f2d",
    Wall.SANDSTONE: "#6e563d",
    Wall.MUSHROOM: "#333a80",
    Wall.SPIDER: "#4a424b",
    Wall.HIVE: "#6a4728",
    Wall.LIHZAHRD: "#5b422a",
    Wall.SKY: "#596d76",
    Wall.OBSIDIAN: "#281f33",
    Wall.HELLSTONE: "#542c2c",
    Wall.DUNGEON_GREEN: "#244736",
    Wall.DUNGEON_PINK: "#542d49",
    Wall.WOOD: "#593e28",
    Wall.CLOUD: "#8fa2b8",
}

BIOME_NAMES = {biome: biome.name.replace("_", " ").title() for biome in Biome}

# Terraria 1.4.5.7 TileID.Sets.SpreadsCorruption / SpreadsCrimson / SpreadsHallow
CORRUPTION_TILES: tuple[Tile, ...] = (
    Tile.EBONSTONE,
    Tile.CORRUPT_GRASS,
    Tile.EBONSAND,
    Tile.CORRUPT_HARDENED_SAND,
    Tile.CORRUPT_SANDSTONE,
    Tile.PURPLE_ICE,
    Tile.CORRUPT_JUNGLE_GRASS,
    Tile.CORRUPT_THORNS,
)
CRIMSON_TILES: tuple[Tile, ...] = (
    Tile.CRIMSTONE,
    Tile.CRIMSON_GRASS,
    Tile.CRIMSAND,
    Tile.CRIMSON_HARDENED_SAND,
    Tile.CRIMSON_SANDSTONE,
    Tile.RED_ICE,
    Tile.CRIMSON_JUNGLE_GRASS,
    Tile.CRIMSON_THORNS,
)
HALLOW_TILES: tuple[Tile, ...] = (
    Tile.PEARLSTONE,
    Tile.HALLOW_GRASS,
    Tile.PEARLSAND,
    Tile.HALLOW_HARDENED_SAND,
    Tile.HALLOW_SANDSTONE,
    Tile.PINK_ICE,
)
DUNGEON_TILES: tuple[Tile, ...] = (
    Tile.DUNGEON_BRICK,
    Tile.DUNGEON_BRICK_GREEN,
    Tile.DUNGEON_BRICK_PINK,
    Tile.CRACKED_DUNGEON_BRICK,
)
DUNGEON_WALLS: tuple[Wall, ...] = (
    Wall.DUNGEON,
    Wall.DUNGEON_GREEN,
    Wall.DUNGEON_PINK,
)

# Terraria 1.4.5.7 WorldGen.hardUpdateWorld / WorldGen.Convert material maps.
# Note: Dirt, Mud, and Snow NEVER convert directly to stone in Terraria.
INFECTED_TILE_MAP: dict[Biome, dict[Tile, Tile]] = {
    Biome.CORRUPTION: {
        Tile.STONE: Tile.EBONSTONE,
        Tile.MOSS_GREEN: Tile.EBONSTONE,
        Tile.MOSS_BLUE: Tile.EBONSTONE,
        Tile.MOSS_RED: Tile.EBONSTONE,
        Tile.MOSS_PURPLE: Tile.EBONSTONE,
        Tile.MOSS_GLOW: Tile.EBONSTONE,
        Tile.GRASS: Tile.CORRUPT_GRASS,
        Tile.SAND: Tile.EBONSAND,
        Tile.HARDENED_SAND: Tile.CORRUPT_HARDENED_SAND,
        Tile.SANDSTONE: Tile.CORRUPT_SANDSTONE,
        Tile.ICE: Tile.PURPLE_ICE,
        Tile.JUNGLE_GRASS: Tile.CORRUPT_JUNGLE_GRASS,
    },
    Biome.CRIMSON: {
        Tile.STONE: Tile.CRIMSTONE,
        Tile.MOSS_GREEN: Tile.CRIMSTONE,
        Tile.MOSS_BLUE: Tile.CRIMSTONE,
        Tile.MOSS_RED: Tile.CRIMSTONE,
        Tile.MOSS_PURPLE: Tile.CRIMSTONE,
        Tile.MOSS_GLOW: Tile.CRIMSTONE,
        Tile.GRASS: Tile.CRIMSON_GRASS,
        Tile.SAND: Tile.CRIMSAND,
        Tile.HARDENED_SAND: Tile.CRIMSON_HARDENED_SAND,
        Tile.SANDSTONE: Tile.CRIMSON_SANDSTONE,
        Tile.ICE: Tile.RED_ICE,
        Tile.JUNGLE_GRASS: Tile.CRIMSON_JUNGLE_GRASS,
    },
    Biome.HALLOW: {
        Tile.STONE: Tile.PEARLSTONE,
        Tile.MOSS_GREEN: Tile.PEARLSTONE,
        Tile.MOSS_BLUE: Tile.PEARLSTONE,
        Tile.MOSS_RED: Tile.PEARLSTONE,
        Tile.MOSS_PURPLE: Tile.PEARLSTONE,
        Tile.MOSS_GLOW: Tile.PEARLSTONE,
        Tile.GRASS: Tile.HALLOW_GRASS,
        Tile.SAND: Tile.PEARLSAND,
        Tile.HARDENED_SAND: Tile.HALLOW_HARDENED_SAND,
        Tile.SANDSTONE: Tile.HALLOW_SANDSTONE,
        Tile.ICE: Tile.PINK_ICE,
    },
}

PURIFY_TILE_MAP: dict[Tile, Tile] = {
    Tile.EBONSTONE: Tile.STONE,
    Tile.CRIMSTONE: Tile.STONE,
    Tile.PEARLSTONE: Tile.STONE,
    Tile.CORRUPT_GRASS: Tile.GRASS,
    Tile.CRIMSON_GRASS: Tile.GRASS,
    Tile.HALLOW_GRASS: Tile.GRASS,
    Tile.EBONSAND: Tile.SAND,
    Tile.CRIMSAND: Tile.SAND,
    Tile.PEARLSAND: Tile.SAND,
    Tile.CORRUPT_HARDENED_SAND: Tile.HARDENED_SAND,
    Tile.CRIMSON_HARDENED_SAND: Tile.HARDENED_SAND,
    Tile.HALLOW_HARDENED_SAND: Tile.HARDENED_SAND,
    Tile.CORRUPT_SANDSTONE: Tile.SANDSTONE,
    Tile.CRIMSON_SANDSTONE: Tile.SANDSTONE,
    Tile.HALLOW_SANDSTONE: Tile.SANDSTONE,
    Tile.PURPLE_ICE: Tile.ICE,
    Tile.RED_ICE: Tile.ICE,
    Tile.PINK_ICE: Tile.ICE,
    Tile.CORRUPT_JUNGLE_GRASS: Tile.JUNGLE_GRASS,
    Tile.CRIMSON_JUNGLE_GRASS: Tile.JUNGLE_GRASS,
    Tile.CORRUPT_THORNS: Tile.AIR,
    Tile.CRIMSON_THORNS: Tile.AIR,
}
