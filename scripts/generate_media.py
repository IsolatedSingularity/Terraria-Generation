"""Regenerate repository visuals and Windows icon from the tested engine."""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from scripts.media_views import crop_world, detail, overview
from terraexplorer.config import Evil, WorldConfig, WorldScale
from terraexplorer.generation import advance_biome_spread, apply_hardmode
from terraexplorer.model import GeneratedWorld
from terraexplorer.pipeline import TerraExplorerPipeline, generate_world
from terraexplorer.render import GENERATION_MILESTONES, add_title_bar, render_world
from terraexplorer.source_generation import apply_meteorite
from terraexplorer.spawn_opportunity import ground_candidate_mass
from terraexplorer.tiles import (
    CORRUPTION_TILES,
    CRIMSON_TILES,
    HALLOW_TILES,
    INFECTED_TILE_MAP,
    Biome,
    Liquid,
    Tile,
    Wall,
)

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
ASSETS = ROOT / "terraexplorer" / "assets"
BG = "#0b1220"
PANEL = "#131d2e"
TEXT = "#e7edf7"
MUTED = "#9fb0c9"
ACCENT = "#63d3c1"
GOLD = "#e4b85c"
LARGE_WORLD_SEED = "Ash Compass"
README_EXTRA_MILESTONES = {
    "Mushroom Patches",
    "Marble",
    "Granite",
    "Create Ocean Caves",
    "Spider Caves",
    "Gem Caves",
    "Micro Biomes",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _quantize_shared_palette(frames: list[Image.Image], colors: int = 255) -> list[Image.Image]:
    """Build one shared palette across all frames to prevent flicker and shrink GIFs."""

    if not frames:
        return []
    sample_count = min(len(frames), 8)
    indices = sorted(
        {round(i * (len(frames) - 1) / max(1, sample_count - 1)) for i in range(sample_count)}
        | ({len(frames) - 2} if len(frames) >= 2 else set())
        | {len(frames) - 1}
    )
    sample_w = min(frames[0].width, 480)
    samples = [
        frames[idx]
        .convert("RGB")
        .resize(
            (sample_w, max(1, round(frames[idx].height * sample_w / max(1, frames[idx].width)))),
            Image.Resampling.NEAREST,
        )
        for idx in indices
    ]
    strip_h = sum(im.height for im in samples)
    composite = Image.new("RGB", (sample_w, strip_h))
    y = 0
    for im in samples:
        composite.paste(im, (0, y))
        y += im.height
    palette_img = composite.quantize(
        colors=colors,
        method=Image.Quantize.FASTOCTREE,
        dither=Image.Dither.NONE,
    )
    return [
        frame.convert("RGB").quantize(palette=palette_img, dither=Image.Dither.NONE)
        for frame in frames
    ]


def _save_gif(
    frames: list[Image.Image],
    path: Path,
    duration: int | list[int],
    *,
    colors: int = 255,
    disposal: int = 1,
) -> None:
    qframes = _quantize_shared_palette(frames, colors=colors)
    qframes[0].save(
        path,
        save_all=True,
        append_images=qframes[1:],
        duration=duration,
        loop=0,
        optimize=True,
        disposal=disposal,
    )


def build_icon() -> None:
    logo = Image.open(ASSETS / "terraexplorer_logo.png").convert("RGBA")
    logo.thumbnail((512, 512), Image.Resampling.LANCZOS)
    logo.save(ASSETS / "terraexplorer_logo.png", optimize=True)

    pixels = np.asarray(logo).copy()
    height, width = pixels.shape[:2]
    rgb = pixels[:, :, :3].astype(np.int16)
    corner = max(8, min(height, width) // 24)
    background_samples = np.concatenate(
        (
            rgb[:corner, :corner].reshape(-1, 3),
            rgb[:corner, -corner:].reshape(-1, 3),
            rgb[-corner:, :corner].reshape(-1, 3),
            rgb[-corner:, -corner:].reshape(-1, 3),
        )
    )
    background = np.median(background_samples, axis=0)
    distance = np.max(np.abs(rgb - background), axis=2)
    alpha = np.clip((distance - 7) * (255 / 24), 0, 255).astype(np.uint8)
    definite_foreground = Image.fromarray((distance >= 31).astype(np.uint8) * 255)
    near_foreground = np.asarray(definite_foreground.filter(ImageFilter.MaxFilter(5))) > 0
    alpha[near_foreground & (distance > 9)] = np.maximum(
        alpha[near_foreground & (distance > 9)],
        170,
    )

    yy, xx = np.indices((height, width))
    brown = (
        (rgb[:, :, 0] > rgb[:, :, 1] + 8)
        & (rgb[:, :, 1] > rgb[:, :, 2] + 4)
        & (rgb[:, :, 0] > 34)
        & (xx >= width * 0.22)
        & (xx <= width * 0.78)
        & (yy >= height * 0.27)
        & (yy <= height * 0.95)
    )
    pixels[brown, :3] = np.clip(pixels[brown, :3].astype(np.float32) * 0.60, 0, 255).astype(
        np.uint8
    )
    pixels[:, :, 3] = alpha
    readme_logo = Image.fromarray(pixels, mode="RGBA")
    alpha_bounds = readme_logo.getchannel("A").getbbox()
    if alpha_bounds is None:
        readme_logo = logo.copy()
    else:
        padding = 8
        readme_logo = readme_logo.crop(
            (
                max(0, alpha_bounds[0] - padding),
                max(0, alpha_bounds[1] - padding),
                min(readme_logo.width, alpha_bounds[2] + padding),
                min(readme_logo.height, alpha_bounds[3] + padding),
            )
        )
    readme_logo.save(MEDIA / "terraexplorer_readme_logo.png", optimize=True)
    logo.save(
        ASSETS / "terraexplorer.ico",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


def _clone_world(world: GeneratedWorld) -> GeneratedWorld:
    return GeneratedWorld(
        config=world.config,
        tiles=world.tiles.copy(),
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


@lru_cache(maxsize=1)
def _large_reference_world() -> GeneratedWorld:
    return generate_world(
        WorldConfig(
            seed=LARGE_WORLD_SEED,
            scale=WorldScale.SMALL,
            evil=Evil.CORRUPTION,
            hardmode=True,
        )
    )


def _meteor_site(world: GeneratedWorld) -> int:
    width = world.shape[1]
    border = 220 if width >= 1000 else 12
    spawn = int(world.metadata.get("spawn_x", width // 2))
    exclusion = round(width * 0.08)
    protected = [
        marker
        for marker in world.structures
        if marker.kind
        in {"Dungeon", "Jungle temple", "Floating island", "Floating lake", "Aether", "Living tree"}
    ]
    candidates: list[int] = []
    for x in range(border, width - border):
        if abs(x - spawn) <= exclusion:
            continue
        surface_y = int(world.surface[x])
        if any(
            marker.x - 45 <= x <= marker.x + marker.width + 45
            and marker.y - 45 <= surface_y <= marker.y + marker.height + 45
            for marker in protected
        ):
            continue
        y0 = max(0, surface_y - 18)
        y1 = min(world.shape[0], surface_y + 18)
        x0 = max(0, x - 18)
        x1 = min(width, x + 18)
        liquid_tiles = np.count_nonzero(world.liquid_amount[y0:y1, x0:x1])
        cloud_tiles = np.count_nonzero(
            np.isin(world.tiles[y0:y1, x0:x1], (Tile.CLOUD, Tile.RAIN_CLOUD))
        )
        if liquid_tiles < 20 and cloud_tiles == 0:
            candidates.append(x)
    if not candidates:
        return int(np.clip(width * 0.28, border, width - border - 1))
    rng = np.random.default_rng(world.config.seed_value ^ 0x4D455445)
    return candidates[int(rng.integers(0, len(candidates)))]


def _with_media_meteorite(source: GeneratedWorld) -> GeneratedWorld:
    """Apply source-accurate WorldGen.meteor crater geometry (WorldGen.cs:6690-6740)."""
    world = _clone_world(source)
    x = _meteor_site(world)
    rng = np.random.default_rng(world.config.seed_value ^ 0x4D455446)
    apply_meteorite(world, x, rng)
    return world


def _save_readme_generation_gif(config: WorldConfig, path: Path) -> None:
    milestones = set(GENERATION_MILESTONES) | README_EXTRA_MILESTONES
    if not config.hardmode:
        milestones.discard("Hardmode V Transformation")
    frames: list[Image.Image] = []

    def capture(spec, world: GeneratedWorld) -> None:
        if spec.name not in milestones:
            return
        frames.append(
            add_title_bar(
                overview(world, size=(1120, 320)),
                spec.name,
                spec.phase.value,
            )
        )

    final_world = TerraExplorerPipeline().generate(config, snapshot=capture)
    meteor_world = _with_media_meteorite(final_world)
    frames.append(
        add_title_bar(
            overview(meteor_world, size=(1120, 320)),
            "METEORITE IMPACT",
            "post-generation WorldGen.meteor crater",
        )
    )
    _save_gif(
        frames,
        path,
        duration=[400] * (len(frames) - 1) + [2200],
        colors=255,
        disposal=1,
    )


def _marker_anchor(
    world: GeneratedWorld, kind: str, *, prefer: str = "largest"
) -> tuple[int, int] | None:
    markers = [marker for marker in world.structures if marker.kind == kind]
    if not markers:
        return None
    if prefer == "median_x":
        ordered = sorted(markers, key=lambda item: item.x + item.width // 2)
        marker = ordered[len(ordered) // 2]
    else:
        marker = max(markers, key=lambda item: item.width * item.height)
    return marker.x + marker.width // 2, marker.y + marker.height // 2


def _mask_anchor(mask: np.ndarray) -> tuple[int, int]:
    component = _largest_connected_component(mask)
    if not len(component):
        return mask.shape[1] // 2, mask.shape[0] // 2
    return round(float(component[:, 1].mean())), round(float(component[:, 0].mean()))


def _solve_non_crossing_x(
    anchors: list[float],
    widths: list[float],
    min_x: float,
    max_x: float,
    gap: float = 16.0,
) -> list[float]:
    """1D monotone solver keeping labels close to true anchor x with zero crossovers."""
    if not anchors:
        return []
    centers = list(anchors)
    n = len(centers)
    for _ in range(40):
        # Clamp within canvas margin.
        for i in range(n):
            half = widths[i] * 0.5
            centers[i] = max(min_x + half, min(max_x - half, centers[i]))
        # Push overlapping adjacent labels apart while preserving left-to-right order.
        changed = False
        for i in range(n - 1):
            needed = (widths[i] + widths[i + 1]) * 0.5 + gap
            dist = centers[i + 1] - centers[i]
            if dist < needed:
                shift = (needed - dist) * 0.52
                centers[i] -= shift
                centers[i + 1] += shift
                changed = True
        if not changed:
            break
    # Final clamp pass right-to-left then left-to-right.
    centers[0] = max(min_x + widths[0] * 0.5, centers[0])
    for i in range(1, n):
        needed = (widths[i - 1] + widths[i]) * 0.5 + gap
        centers[i] = max(centers[i], centers[i - 1] + needed)
    centers[-1] = min(max_x - widths[-1] * 0.5, centers[-1])
    for i in range(n - 2, -1, -1):
        needed = (widths[i] + widths[i + 1]) * 0.5 + gap
        centers[i] = min(centers[i], centers[i + 1] - needed)
    return centers


def _draw_corner_frame(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: str,
    arm: int = 8,
) -> None:
    """Subtle tactical corner brackets instead of noisy solid rectangles."""
    arm = max(3, min(arm, (x1 - x0) // 2, (y1 - y0) // 2))
    # Top-left
    draw.line((x0, y0, x0 + arm, y0), fill=color, width=2)
    draw.line((x0, y0, x0, y0 + arm), fill=color, width=2)
    # Top-right
    draw.line((x1 - arm, y0, x1, y0), fill=color, width=2)
    draw.line((x1, y0, x1, y0 + arm), fill=color, width=2)
    # Bottom-left
    draw.line((x0, y1, x0 + arm, y1), fill=color, width=2)
    draw.line((x0, y1 - arm, x0, y1), fill=color, width=2)
    # Bottom-right
    draw.line((x1 - arm, y1, x1, y1), fill=color, width=2)
    draw.line((x1, y1 - arm, x1, y1), fill=color, width=2)


def _draw_clean_callout_row(
    draw: ImageDraw.ImageDraw,
    items: list[tuple[str, tuple[int, int], str]],
    *,
    world_shape: tuple[int, int],
    image_box: tuple[int, int, int, int],
    side: str,
) -> None:
    """Draw strictly non-crossing staggered orthogonal callouts above or below the map."""
    image_x, image_y, image_width, image_height = image_box
    world_height, world_width = world_shape
    label_font = font(12, bold=True)

    # Sort strictly by horizontal anchor position to guarantee zero leader crossings.
    sorted_items = sorted(items, key=lambda item: item[1][0])
    anchors = [image_x + wx / world_width * image_width for _, (wx, _), _ in sorted_items]
    widths = [float(draw.textlength(label, font=label_font)) for label, _, _ in sorted_items]
    label_xs = _solve_non_crossing_x(
        anchors,
        widths,
        min_x=float(image_x - 32),
        max_x=float(image_x + image_width + 32),
        gap=18.0,
    )

    # Assign staggered elbow tracks when horizontal segments overlap in x so no lines collide.
    segments = [(min(ax, lx), max(ax, lx)) for ax, lx in zip(anchors, label_xs, strict=True)]
    tracks: list[list[tuple[float, float]]] = []
    tiers: list[int] = []
    for seg_lo, seg_hi in segments:
        if seg_hi - seg_lo < 2.0:
            tiers.append(0)
            continue
        placed_tier = None
        for t_idx, track in enumerate(tracks):
            if all(seg_hi + 4.0 < lo or seg_lo - 4.0 > hi for lo, hi in track):
                track.append((seg_lo, seg_hi))
                placed_tier = t_idx
                break
        if placed_tier is None:
            placed_tier = len(tracks)
            tracks.append([(seg_lo, seg_hi)])
        tiers.append(placed_tier)

    max_tier = max(tiers, default=0)
    tier_step = 5
    margin_pad = 12 + max_tier * tier_step

    for (label, (wx, wy), accent), lx, tier in zip(sorted_items, label_xs, tiers, strict=True):
        ax = image_x + round(wx / world_width * image_width)
        ay = image_y + round(wy / world_height * image_height)
        lx_i = round(lx)
        offset = 10 + tier * tier_step
        if side == "top":
            elbow_y = image_y - offset
            stem_end = image_y - margin_pad - 6
            text_y = stem_end - 18
        else:
            elbow_y = image_y + image_height + offset
            stem_end = image_y + image_height + margin_pad + 6
            text_y = stem_end + 4

        draw.line((ax, ay, ax, elbow_y), fill=accent, width=1)
        if abs(lx_i - ax) >= 2:
            draw.line((ax, elbow_y, lx_i, elbow_y), fill=accent, width=1)
        draw.line((lx_i, elbow_y, lx_i, stem_end), fill=accent, width=1)
        draw.ellipse((ax - 3, ay - 3, ax + 3, ay + 3), fill=BG, outline=accent, width=2)

        tw = draw.textlength(label, font=label_font)
        draw.text((lx_i - tw / 2, text_y), label, fill=TEXT, font=label_font)


def _build_feature_distribution(world: GeneratedWorld) -> Image.Image:
    rendered = render_world(
        world,
        scale=1,
        biome_overlay=False,
        markers=False,
        material_texture=False,
    ).resize((1400, 400), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (1560, 636), BG)
    canvas.paste(rendered, (80, 122))
    draw = ImageDraw.Draw(canvas)

    # Crisp subtle frame around the panoramic map.
    draw.rectangle((79, 121, 1480, 522), outline="#263449", width=1)

    title_font = font(22, bold=True)
    title = f"FEATURE DISTRIBUTION | {LARGE_WORLD_SEED.upper()}"
    draw.text(
        ((canvas.width - draw.textlength(title, font=title_font)) / 2, 12),
        title,
        fill=TEXT,
        font=title_font,
    )

    # Draw tactical corner brackets ONLY for hero landmarks (no 60-box clutter!).
    hero_styles = {
        "Dungeon": "#6ea3e2",
        "Jungle temple": "#e0a85a",
        "Aether": "#c9a0ef",
        "Pyramid": "#e4c26b",
        "Living tree": "#71c16b",
        "Floating island": "#9bc6e5",
        "Floating lake": "#5db3e6",
        "Meteorite": "#c784b8",
        "Underground ocean": "#4da6d9",
    }
    for marker in world.structures:
        color = hero_styles.get(marker.kind)
        if color is None:
            continue
        x0 = 80 + round(marker.x / world.shape[1] * 1400)
        x1 = 80 + round((marker.x + marker.width) / world.shape[1] * 1400)
        y0 = 122 + round(marker.y / world.shape[0] * 400)
        y1 = 122 + round((marker.y + marker.height) / world.shape[0] * 400)
        _draw_corner_frame(draw, x0, y0, max(x0 + 6, x1), max(y0 + 6, y1), color, arm=7)

    spawn_x = int(world.metadata["spawn_x"])
    snow_x = int(world.metadata["snow_x"])
    desert_x = int(world.metadata["desert_x"])
    jungle_x = int(world.metadata["jungle_x"])
    meteor_x = int(world.metadata["media_meteorite_x"])

    top_candidates = [
        ("WEST OCEAN", (120, int(world.surface[120])), "#5db3e6"),
        ("LIVING TREE", _marker_anchor(world, "Living tree"), "#71c16b"),
        ("METEORITE", (meteor_x, int(world.surface[meteor_x])), "#c784b8"),
        ("FLOATING ISLANDS", _marker_anchor(world, "Floating island"), "#9bc6e5"),
        ("CLOUD LAKE", _marker_anchor(world, "Floating lake"), "#5db3e6"),
        ("PYRAMID", _marker_anchor(world, "Pyramid"), "#e4c26b"),
        ("SPAWN FOREST", (spawn_x, int(world.surface[spawn_x])), GOLD),
        ("SNOW", (snow_x, int(world.surface[snow_x]) + 35), "#a9d9e8"),
        ("DUNGEON", _marker_anchor(world, "Dungeon"), "#6ea3e2"),
        ("EAST OCEAN", (world.shape[1] - 120, int(world.surface[-120])), "#5db3e6"),
    ]
    top_items = [(lbl, pt, col) for lbl, pt, col in top_candidates if pt is not None]

    # Pick well-separated anchors across the lower hemisphere so elbows drop cleanly.
    evil_mask = np.isin(world.tiles, CORRUPTION_TILES + CRIMSON_TILES)
    hallow_mask = np.isin(world.tiles, HALLOW_TILES)
    jungle_mask = world.biomes == Biome.JUNGLE
    temple_pt = _marker_anchor(world, "Jungle temple")
    jungle_pt = (max(480, jungle_x - 320), int(world.layers.rock_layer + 120))
    if np.any(jungle_mask):
        jy, jx = np.nonzero(jungle_mask)
        left_x = int(np.percentile(jx, 18))
        col_y = jy[np.abs(jx - left_x) < 12]
        if len(col_y):
            jungle_pt = (left_x, int(np.median(col_y)))

    hive_markers = sorted(
        (m for m in world.structures if m.kind == "Hive"),
        key=lambda m: m.x + m.width // 2,
    )
    hive_pt = None
    if hive_markers:
        # Pick a Hive clearly left or right of the Temple to prevent anchor collision.
        if temple_pt is not None:
            left_hives = [m for m in hive_markers if (m.x + m.width // 2) < temple_pt[0] - 140]
            chosen_hive = left_hives[-1] if left_hives else hive_markers[0]
        else:
            chosen_hive = hive_markers[len(hive_markers) // 2]
        hive_pt = (chosen_hive.x + chosen_hive.width // 2, chosen_hive.y + chosen_hive.height // 2)

    evil_pt = None
    if np.any(evil_mask):
        ey, ex = np.nonzero(evil_mask)
        target_x = int(np.percentile(ex, 28))
        col_y = ey[np.abs(ex - target_x) < 16]
        evil_pt = (target_x, int(np.median(col_y)) if len(col_y) else int(np.median(ey)))

    ruined_markers = sorted(
        (m for m in world.structures if m.kind == "Ruined house"),
        key=lambda m: abs((m.x + m.width // 2) - round(world.shape[1] * 0.51)),
    )
    ruined_pt = (
        (ruined_markers[0].x + ruined_markers[0].width // 2, ruined_markers[0].y + 8)
        if ruined_markers
        else None
    )

    bottom_candidates = [
        ("AETHER", _marker_anchor(world, "Aether"), "#c9a0ef"),
        ("JUNGLE", jungle_pt, "#55b56a"),
        ("HIVES", hive_pt, "#d99b38"),
        ("JUNGLE TEMPLE", temple_pt, "#e0a85a"),
        (
            "GLOWING MUSHROOM",
            _marker_anchor(world, "Glowing mushroom", prefer="median_x"),
            "#707df0",
        ),
        ("CORRUPTION", evil_pt, "#a06cd5"),
        ("DESERT", (desert_x, int(world.layers.rock_layer + 80)), "#d8bd75"),
        ("RUINED HOUSES", ruined_pt, "#f07b42"),
        ("HALLOW", _mask_anchor(hallow_mask) if np.any(hallow_mask) else None, "#e0a1d4"),
        ("UNDERGROUND OCEAN", _marker_anchor(world, "Underground ocean"), "#4da6d9"),
    ]
    bottom_items = [(lbl, pt, col) for lbl, pt, col in bottom_candidates if pt is not None]

    image_box = (80, 122, 1400, 400)
    _draw_clean_callout_row(
        draw, top_items, world_shape=world.shape, image_box=image_box, side="top"
    )
    _draw_clean_callout_row(
        draw, bottom_items, world_shape=world.shape, image_box=image_box, side="bottom"
    )

    # Compact footer tally for repeated minor structures (instead of visual box clutter).
    counts = {}
    for m in world.structures:
        counts[m.kind] = counts.get(m.kind, 0) + 1
    summary = (
        f"4200 x 1200 Small World  |  "
        f"{counts.get('Underground cabin', 0)} Cabins  ·  "
        f"{counts.get('Minecart track', 0)} Minecart Tracks  ·  "
        f"{counts.get('Ruined house', 0)} Ruined Houses  ·  "
        f"{counts.get('Hive', 0)} Hives  ·  "
        f"{counts.get('Glowing mushroom', 0)} Mushroom Caverns  ·  "
        f"{counts.get('Granite biome', 0)} Granite  ·  "
        f"{counts.get('Marble biome', 0)} Marble  ·  "
        f"{counts.get('Spider cave', 0)} Spider Nests"
    )
    sum_font = font(12)
    draw.text(
        ((canvas.width - draw.textlength(summary, font=sum_font)) / 2, 602),
        summary,
        fill=MUTED,
        font=sum_font,
    )
    return canvas


def build_world_media() -> None:
    config = WorldConfig(
        seed="TerraExplorer", scale=WorldScale.SMALL, evil=Evil.CORRUPTION, hardmode=True
    )
    _save_readme_generation_gif(config, MEDIA / "terraexplorer_generation.gif")
    reference_world = _with_media_meteorite(_large_reference_world())
    _build_feature_distribution(reference_world).save(
        MEDIA / "terraexplorer_world.png",
        optimize=True,
    )


def _find_opposition_window(world: GeneratedWorld) -> tuple[int, int]:
    """Locate a cavern window where Hardmode Evil and Hallow legs are approaching across Stone."""
    evil_mask = np.isin(world.tiles, CORRUPTION_TILES + CRIMSON_TILES)
    hallow_mask = np.isin(world.tiles, HALLOW_TILES)
    best_score = -1.0
    best_xy = (round(sum(world.metadata["hardmode_origins"]) / 2), world.layers.rock_layer + 220)
    for y in range(world.layers.rock_layer + 80, world.layers.underworld - 90, 12):
        e_xs = np.flatnonzero(evil_mask[y])
        h_xs = np.flatnonzero(hallow_mask[y])
        if not len(e_xs) or not len(h_xs):
            continue
        # Find inner opposing edges between Evil and Hallow.
        if e_xs.mean() < h_xs.mean():
            left_edge = int(e_xs.max())
            right_edge = int(h_xs.min())
        else:
            left_edge = int(h_xs.max())
            right_edge = int(e_xs.min())
        gap = right_edge - left_edge
        # Ideal visual gap: 45 to 110 tiles of convertible pure Stone so fronts march & collide!
        if 36 <= gap <= 125:
            cx = (left_edge + right_edge) // 2
            stone_band = np.count_nonzero(
                world.tiles[
                    max(0, y - 55) : min(world.shape[0], y + 55),
                    max(0, cx - 95) : min(world.shape[1], cx + 95),
                ]
                == Tile.STONE
            )
            score = stone_band - abs(gap - 72) * 38
            if score > best_score:
                best_score = score
                best_xy = (cx, y)
    return best_xy


def _dilate_mask(mask: np.ndarray, radius: int = 8) -> np.ndarray:
    """Fast separable binary dilation to locate active infection contact frontiers."""
    h, w = mask.shape
    out = mask.copy()
    for shift in range(1, radius + 1):
        out[:, shift:] |= mask[:, :-shift]
        out[:, :-shift] |= mask[:, shift:]
    vert = out.copy()
    for shift in range(1, radius + 1):
        vert[shift:, :] |= out[:-shift, :]
        vert[:-shift, :] |= out[shift:, :]
    return vert


def build_idle_world_evolution() -> None:
    scenarios = (
        (
            "idle_corruption.gif",
            "Ebon Spire",
            Evil.CORRUPTION,
            False,
            "CORRUPTION UNCHECKED",
        ),
        (
            "idle_crimson.gif",
            "The Red Burrow",
            Evil.CRIMSON,
            False,
            "CRIMSON UNCHECKED",
        ),
        (
            "idle_opposition.gif",
            "Two Fronts at Dusk 20",
            Evil.CORRUPTION,
            True,
            "CORRUPTION AGAINST HALLOW",
        ),
    )
    for filename, seed, evil, include_hallow, title in scenarios:
        config = WorldConfig(seed=seed, evil=evil, scale=WorldScale.SMALL)
        world = generate_world(config)
        rng = np.random.default_rng(config.seed_value ^ 0x1D1E5EED)
        if include_hallow:
            apply_hardmode(world, rng)
            center_x, center_y = _find_opposition_window(world)
            iters_per_frame = 4
        else:
            world.metadata["hardmode"] = True
            # Frame a genuine active contact frontier where Ebonstone/Crimstone borders
            # broad Stone/Ice/Sand/Sandstone host terrain so conversion advances visibly.
            center_x = int(world.metadata["evil_x"])
            evil_set = CORRUPTION_TILES if evil is Evil.CORRUPTION else CRIMSON_TILES
            evil_mask = np.isin(world.tiles, evil_set)
            hosts_mask = np.isin(
                world.tiles,
                (
                    Tile.STONE,
                    Tile.ICE,
                    Tile.SAND,
                    Tile.HARDENED_SAND,
                    Tile.SANDSTONE,
                    Tile.MOSS_GREEN,
                    Tile.MOSS_BLUE,
                    Tile.MOSS_RED,
                    Tile.MOSS_PURPLE,
                ),
            )
            frontier_hosts = hosts_mask & _dilate_mask(evil_mask, radius=6)
            ey_pts, ex_pts = np.nonzero(evil_mask)
            best_xy = (center_x, world.layers.world_surface + 65)
            if len(ey_pts):
                best_score = -1
                y_lo = max(110, int(ey_pts.min()) + 20)
                y_hi = min(world.shape[0] - 110, int(ey_pts.max()) + 60)
                x_lo = max(160, int(ex_pts.min()) - 40)
                x_hi = min(world.shape[1] - 160, int(ex_pts.max()) + 40)
                for cy in range(y_lo, y_hi + 1, 14):
                    for cx in range(x_lo, x_hi + 1, 20):
                        e_cnt = int(
                            np.count_nonzero(evil_mask[cy - 60 : cy + 60, cx - 90 : cx + 90])
                        )
                        h_cnt = int(
                            np.count_nonzero(hosts_mask[cy - 60 : cy + 60, cx - 90 : cx + 90])
                        )
                        f_cnt = int(
                            np.count_nonzero(frontier_hosts[cy - 60 : cy + 60, cx - 90 : cx + 90])
                        )
                        if e_cnt >= 900 and h_cnt >= 3500 and f_cnt >= 250:
                            score = f_cnt * 6 + min(e_cnt, 5500) + min(h_cnt, 11000)
                            if score > best_score:
                                best_score = score
                                best_xy = (cx, cy)
            center_x, center_y = best_xy
            iters_per_frame = 3 if evil is Evil.CORRUPTION else 5

        world = crop_world(world, center_x - 152, center_y - 102, 304, 204)

        frames: list[Image.Image] = []
        captures = 11
        evil_tile_set = CORRUPTION_TILES if evil is Evil.CORRUPTION else CRIMSON_TILES
        for capture_index in range(captures):
            inner_tiles = world.tiles[32:172, 32:272]
            evil_count = int(np.count_nonzero(np.isin(inner_tiles, evil_tile_set)))
            hallow_count = int(np.count_nonzero(np.isin(inner_tiles, HALLOW_TILES)))
            subtitle = (
                f"step {capture_index:02d} | 1.4.5.7 hardUpdateWorld + SpreadGrass | "
                f"evil {evil_count:,}"
            )
            if include_hallow:
                subtitle += f" | Hallow {hallow_count:,}"
            frames.append(
                add_title_bar(
                    detail(world, 32, 32, 240, 140, 4, biome_overlay=False),
                    title,
                    subtitle,
                )
            )
            if capture_index < captures - 1:
                advance_biome_spread(world, rng, iterations=iters_per_frame)

        _save_gif(
            frames,
            MEDIA / filename,
            duration=[480] * (len(frames) - 1) + [1800],
            colors=255,
            disposal=1,
        )


def _clear_media_hazards(world: GeneratedWorld) -> None:
    all_evil = CORRUPTION_TILES + CRIMSON_TILES + HALLOW_TILES
    for src_biome, mapping in INFECTED_TILE_MAP.items():
        del src_biome
        for pure, infected in mapping.items():
            world.tiles[world.tiles == infected] = pure
    world.tiles[np.isin(world.tiles, (Tile.CORRUPT_THORNS, Tile.CRIMSON_THORNS))] = Tile.AIR
    world.biomes[np.isin(world.biomes, (Biome.CORRUPTION, Biome.CRIMSON, Biome.HALLOW))] = (
        Biome.FOREST
    )
    del all_evil


def _seed_media_hazards(world: GeneratedWorld, scenario: str, technique: str) -> tuple[Biome, ...]:
    _clear_media_hazards(world)
    world.metadata["hardmode"] = True
    # Ensure convertible Stone bedrock below surface Dirt so underground fronts visibly march
    # while surface Grass/Dirt stays faithful to 1.4.5.7 (Dirt never turns to stone).
    h, w = world.shape
    for x in range(w):
        rock_start = min(h - 10, int(world.surface[x]) + 18)
        col = world.tiles[rock_start:, x]
        col[col == Tile.DIRT] = Tile.STONE
    if technique == "chlorophyte":
        # Jungle Mud pocket around the Chlorophyte cluster so real Mud growth & purification occur!
        mud_region = world.tiles[55:125, 102:165]
        mud_region[np.isin(mud_region, (Tile.STONE, Tile.DIRT))] = Tile.MUD
        world.biomes[55:125, 102:165] = Biome.JUNGLE

    evil = Biome.CORRUPTION if world.config.evil is Evil.CORRUPTION else Biome.CRIMSON
    hazards = (evil, Biome.HALLOW) if scenario == "all" else (evil,)
    for index, biome in enumerate(hazards):
        x0, x1 = (94, 102) if index == 0 else (158, 166)
        patch = world.tiles[:, x0:x1]
        lut = INFECTED_TILE_MAP[biome]
        converted_mask = np.zeros(patch.shape, dtype=bool)
        for pure, infected in lut.items():
            m = patch == pure
            patch[m] = infected
            converted_mask |= m
        world.biomes[:, x0:x1][converted_mask] = biome
    return hazards


def _install_media_containment(world: GeneratedWorld, technique: str) -> int:
    barrier_x = 120
    if technique == "trench":
        world.tiles[:, barrier_x - 1 : barrier_x + 2] = Tile.AIR
        world.walls[:, barrier_x - 1 : barrier_x + 2] = Wall.NONE
        world.liquid_amount[:, barrier_x - 1 : barrier_x + 2] = 0
        world.liquid_kind[:, barrier_x - 1 : barrier_x + 2] = Liquid.NONE
        # Line top surface grass lip with Wood (canonical Terraria thorn-proof trench!).
        for edge_x in (barrier_x - 2, barrier_x + 2):
            ty = int(np.clip(world.surface[edge_x], 2, world.shape[0] - 12))
            world.tiles[ty - 1 : ty + 10, edge_x] = Tile.WOOD
    elif technique == "sunflowers":
        for x in range(barrier_x - 6, barrier_x + 9, 2):
            y = int(np.clip(world.surface[x], 2, world.shape[0] - 2))
            world.tiles[y - 1, x] = Tile.SUNFLOWER
    elif technique == "chlorophyte":
        world.tiles[82:87, barrier_x - 1 : barrier_x + 4] = Tile.CHLOROPHYTE
    else:
        x0, x1, top, bottom = 115, 151, 22, 118
        world.tiles[top:bottom, x0 : x0 + 3] = Tile.OBSIDIAN_BRICK
        world.tiles[top:bottom, x1 - 3 : x1] = Tile.OBSIDIAN_BRICK
        world.tiles[top : top + 3, x0:x1] = Tile.OBSIDIAN_BRICK
        world.tiles[bottom - 3 : bottom, x0:x1] = Tile.OBSIDIAN_BRICK
    return barrier_x


def build_hazard_containment_animation() -> None:
    scenarios = (
        ("corruption", "Violet Quarantine", Evil.CORRUPTION, "trench", "THREE-TILE TRENCH"),
        ("crimson", "Red Garden", Evil.CRIMSON, "sunflowers", "SUNFLOWER CORDON"),
        ("corruption", "Verdant Defense", Evil.CORRUPTION, "chlorophyte", "CHLOROPHYTE DEFENSE"),
        ("all", "Three Front Siege", Evil.CRIMSON, "bastion", "BRICK BASTION"),
    )
    states = []
    for scenario, seed, evil, technique, title in scenarios:
        source = generate_world(WorldConfig(seed=seed, evil=evil, scale=WorldScale.SMALL))
        x = int(source.metadata["spawn_x"])
        world = crop_world(source, x - 120, int(source.surface[x]) - 24, 240, 140)
        hazards = _seed_media_hazards(world, scenario, technique)
        barrier_x = _install_media_containment(world, technique)
        rng = np.random.default_rng(world.config.seed_value ^ 0x48415A)
        states.append((title, technique, world, hazards, barrier_x, rng))

    frames: list[Image.Image] = []
    for cycle in range(10):
        cards: list[Image.Image] = []
        for title, technique, world, hazards, barrier_x, rng in states:
            counts = [int(np.count_nonzero(world.biomes == biome)) for biome in hazards]
            count_text = "/".join(f"{count:,}" for count in counts)
            image = render_world(world, scale=2, markers=False, biome_overlay=False)
            draw = ImageDraw.Draw(image)
            draw.line((barrier_x * 2, 0, barrier_x * 2, image.height - 1), fill=GOLD, width=2)
            cards.append(
                add_title_bar(
                    image,
                    title,
                    f"1.4.5.7 rules | step {cycle:02d} | infected {count_text}",
                )
            )
            if cycle < 9:
                advance_biome_spread(
                    world,
                    rng,
                    iterations=5,
                    grow_thorns=(technique != "trench"),
                )
        frames.append(_card_grid(cards))

    _save_gif(
        frames,
        MEDIA / "containment_lab.gif",
        duration=[540] * (len(frames) - 1) + [1800],
        colors=255,
        disposal=1,
    )


def build_biome_study() -> None:
    studies = (
        ("FOREST", Evil.CORRUPTION),
        ("SNOW", Evil.CORRUPTION),
        ("DESERT", Evil.CRIMSON),
        ("JUNGLE", Evil.CRIMSON),
        ("CORRUPTION", Evil.CORRUPTION),
        ("CRIMSON", Evil.CRIMSON),
        ("GLOWING MUSHROOM", Evil.CORRUPTION),
        ("AETHER", Evil.CORRUPTION),
        ("METEORITE", Evil.CRIMSON),
        ("UNDERGROUND OCEAN", Evil.CORRUPTION),
        ("SPIDER NEST", Evil.CRIMSON),
        ("UNDERWORLD", Evil.CRIMSON),
    )
    fixed_seeds = dict(
        zip(
            (s[0] for s in studies),
            (
                "Violet Scar",
                "Salt Cathedral",
                "World Below",
                "Red Descent",
                "Glass Horizon",
                "Cinder Archive",
                "Emerald Hunger",
                "Ash Compass",
                "Iron Orchard",
                "Ash Compass",
                "Deep Lantern",
                "The Long Way Down",
            ),
            strict=True,
        )
    )
    cards: list[Image.Image] = []
    selected_seeds: dict[str, str] = {}
    scale = 3
    crop_width, crop_height = 180, 115
    for label, evil in studies:
        seed = fixed_seeds[label]
        base_world = _biome_candidate_world(seed, evil)
        world, mask, center, surface_aligned, descriptor = _biome_subject(base_world, label)
        left, top, _score, subject_count = _best_subject_crop(
            world,
            mask,
            center,
            crop_width,
            crop_height,
            surface_aligned=surface_aligned,
            sky_headroom=14 if label == "DESERT" else None,
        )
        selected_seeds[label] = seed
        image = detail(
            world,
            left,
            top,
            crop_width,
            crop_height,
            scale,
            biome_overlay=False,
            material_texture=True,
        )
        cards.append(
            add_title_bar(
                image,
                label,
                f"seed {seed} | 180x115 tiles | {descriptor.format(count=subject_count)}",
            )
        )

    canvas = _card_grid(cards, columns=2)
    canvas.save(MEDIA / "biome_atlas.png", optimize=True)
    (MEDIA / "biome_seeds.json").write_text(
        json.dumps(selected_seeds, indent=2),
        encoding="utf-8",
    )


@lru_cache(maxsize=2)
def _biome_candidate_world(seed: str, evil: Evil) -> GeneratedWorld:
    return generate_world(WorldConfig(seed=seed, evil=evil, scale=WorldScale.SMALL))


def _biome_subject(
    world: GeneratedWorld,
    label: str,
) -> tuple[GeneratedWorld, np.ndarray, tuple[int, int], bool, str]:
    if label == "FOREST":
        x = int(world.metadata["spawn_x"])
        return (
            world,
            (world.biomes == Biome.FOREST)
            | (world.tiles == Tile.TREE)
            | (world.tiles == Tile.LEAF),
            (x, int(world.surface[x])),
            True,
            "{count:,} Forest tiles",
        )
    if label == "SNOW":
        x = int(world.metadata["snow_x"])
        return (
            world,
            world.biomes == Biome.SNOW,
            (x, int(world.surface[x])),
            True,
            "{count:,} Snow tiles",
        )
    if label == "DESERT":
        x = int(world.metadata["desert_x"])
        return (
            world,
            world.biomes == Biome.DESERT,
            (x, int(world.surface[x])),
            True,
            "{count:,} Desert tiles",
        )
    if label == "JUNGLE":
        x = int(world.metadata["jungle_x"])
        return (
            world,
            world.biomes == Biome.JUNGLE,
            (x, int(world.surface[x])),
            True,
            "{count:,} Jungle tiles",
        )
    if label == "CORRUPTION":
        x = int(world.metadata["evil_x"])
        return (
            world,
            np.isin(world.tiles, CORRUPTION_TILES),
            (x, int(world.surface[x])),
            True,
            "{count:,} Corrupt tiles",
        )
    if label == "CRIMSON":
        x = int(world.metadata["evil_x"])
        return (
            world,
            np.isin(world.tiles, CRIMSON_TILES),
            (x, int(world.surface[x])),
            True,
            "{count:,} Crimson tiles",
        )
    if label == "GLOWING MUSHROOM":
        mask = (
            (world.walls == Wall.MUSHROOM)
            | (world.tiles == Tile.MUSHROOM_GRASS)
            | (world.tiles == Tile.GIANT_MUSHROOM)
        )
        return world, mask, _mask_anchor(mask), False, "{count:,} Mushroom tiles"
    if label == "AETHER":
        shimmer_pos = world.metadata.get("shimmer_position")
        anchor = (
            (int(shimmer_pos[0]), int(shimmer_pos[1]) - 8)
            if shimmer_pos is not None
            else (_marker_anchor(world, "Aether") or (world.shape[1] // 2, world.layers.rock_layer))
        )
        mask = (
            (world.biomes == Biome.SHIMMER)
            | (world.liquid_kind == Liquid.SHIMMER)
            | (world.tiles == Tile.GEM_TREE)
        )
        return world, mask, anchor, False, "{count:,} Aether tiles"
    if label == "METEORITE":
        meteor_world = _with_media_meteorite(world)
        mask = meteor_world.tiles == Tile.METEORITE
        return meteor_world, mask, _mask_anchor(mask), True, "{count:,} Meteorite tiles"
    if label == "UNDERGROUND OCEAN":
        marker = next(marker for marker in world.structures if marker.kind == "Underground ocean")
        mask = np.zeros(world.shape, dtype=bool)
        y0, y1 = marker.y, marker.y + marker.height
        x0, x1 = marker.x, marker.x + marker.width
        mask[y0:y1, x0:x1] = (world.liquid_kind[y0:y1, x0:x1] == Liquid.WATER) & (
            world.liquid_amount[y0:y1, x0:x1] > 0
        )
        anchor = _marker_anchor(world, "Underground ocean") or (x0, y0)
        return world, mask, anchor, False, "{count:,} water tiles"
    if label == "SPIDER NEST":
        mask = (world.walls == Wall.SPIDER) | (world.tiles == Tile.COBWEB)
        return world, mask, _mask_anchor(mask), False, "{count:,} Spider Nest tiles"
    if label == "UNDERWORLD":
        house_anchor = _marker_anchor(world, "Ruined house", prefer="median_x")
        anchor = (
            (
                house_anchor[0],
                min(world.shape[0] - 60, max(world.layers.underworld + 55, house_anchor[1])),
            )
            if house_anchor is not None
            else (world.shape[1] // 2, world.shape[0] - 95)
        )
        mask = (
            (world.tiles == Tile.ASH)
            | (world.tiles == Tile.HELLSTONE)
            | (world.tiles == Tile.OBSIDIAN_BRICK)
            | (world.tiles == Tile.HELLSTONE_BRICK)
            | ((world.liquid_kind == Liquid.LAVA) & (world.liquid_amount > 0))
        )
        return world, mask, anchor, False, "{count:,} Underworld tiles"
    raise ValueError(f"Unknown biome study {label}")


def _best_subject_crop(
    world: GeneratedWorld,
    subject_mask: np.ndarray,
    center: tuple[int, int],
    crop_width: int,
    crop_height: int,
    *,
    surface_aligned: bool,
    sky_headroom: int | None = None,
) -> tuple[int, int, float, int]:
    best_score = -1.0
    best_position = (0, 0, 0)
    center_x, center_y = center
    search_span = 40 if crop_width >= 150 else 24
    minimum_center = max(crop_width // 2, center_x - search_span)
    maximum_center = min(world.shape[1] - crop_width // 2, center_x + search_span)
    headroom = sky_headroom if sky_headroom is not None else max(22, round(crop_height * 0.28))
    for candidate_center in range(minimum_center, maximum_center + 1, 4):
        left = int(np.clip(candidate_center - crop_width // 2, 0, world.shape[1] - crop_width))
        if surface_aligned:
            top_candidates = [int(world.surface[candidate_center]) - headroom]
        else:
            base_top = center_y - crop_height // 2
            top_candidates = list(range(base_top - 12, base_top + 13, 6))
        for top_candidate in top_candidates:
            top = int(np.clip(top_candidate, 0, world.shape[0] - crop_height))
            local_subject = subject_mask[top : top + crop_height, left : left + crop_width]
            subject_count = int(np.count_nonzero(local_subject))
            local_tiles = world.tiles[top : top + crop_height, left : left + crop_width]
            visible = local_tiles != Tile.AIR
            visible |= world.walls[top : top + crop_height, left : left + crop_width] != Wall.NONE
            visible |= world.liquid_amount[top : top + crop_height, left : left + crop_width] > 0
            share = subject_count / max(1, np.count_nonzero(visible))
            score = (
                share
                + min(subject_count, crop_width * crop_height * 0.35) / (crop_width * crop_height)
                - abs(candidate_center - center_x) * 0.001
                - abs((top + crop_height // 2) - center_y) * 0.0005
            )
            if score > best_score:
                best_score = score
                best_position = (left, top, subject_count)
    return best_position[0], best_position[1], best_score, best_position[2]


def _card_grid(cards: list[Image.Image], columns: int = 2) -> Image.Image:
    gap = 8
    rows = math.ceil(len(cards) / columns)
    card_width, card_height = cards[0].size
    canvas = Image.new(
        "RGB",
        (card_width * columns + gap * (columns - 1), card_height * rows + gap * (rows - 1)),
        BG,
    )
    for index, card in enumerate(cards):
        canvas.paste(
            card,
            ((index % columns) * (card_width + gap), (index // columns) * (card_height + gap)),
        )
    return canvas


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    visited = np.zeros(mask.shape, dtype=bool)
    largest: list[tuple[int, int]] = []
    height, width = mask.shape
    for start_y, start_x in np.argwhere(mask):
        y = int(start_y)
        x = int(start_x)
        if visited[y, x]:
            continue
        visited[y, x] = True
        component: list[tuple[int, int]] = []
        pending = [(y, x)]
        while pending:
            current_y, current_x = pending.pop()
            component.append((current_y, current_x))
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if delta_y == 0 and delta_x == 0:
                        continue
                    next_y = current_y + delta_y
                    next_x = current_x + delta_x
                    if not (0 <= next_y < height and 0 <= next_x < width):
                        continue
                    if mask[next_y, next_x] and not visited[next_y, next_x]:
                        visited[next_y, next_x] = True
                        pending.append((next_y, next_x))
        if len(component) > len(largest):
            largest = component
    return np.asarray(largest, dtype=np.int16).reshape(-1, 2)


def _depth_name(world: GeneratedWorld, tile_y: int) -> str:
    space_boundary = round(world.layers.world_surface * 0.67)
    if tile_y <= space_boundary:
        return "SPACE"
    if tile_y < world.layers.world_surface:
        return "SURFACE"
    if tile_y < world.layers.rock_layer:
        return "UNDERGROUND"
    if tile_y < world.layers.underworld:
        return "CAVERNS"
    return "UNDERWORLD"


def build_depth_descent() -> None:
    """True 1:1 native-aspect vertical descent from Space to Underworld (zero stretching)."""
    world = _with_media_meteorite(
        generate_world(
            WorldConfig(
                seed="The Long Way Down",
                scale=WorldScale.SMALL,
                evil=Evil.CRIMSON,
                hardmode=True,
            )
        )
    )
    # Pick a scenic 960-tile-wide native vertical column containing a Floating Island +
    # surface landmarks + Hardmode V + Underworld Ruined Houses at exact 1:1 square pixels!
    slice_w = 960
    islands = [m for m in world.structures if m.kind == "Floating island"]
    center_x = islands[0].x + islands[0].width // 2 if islands else world.shape[1] // 2
    left_x = int(np.clip(center_x - slice_w // 2, 350, world.shape[1] - 350 - slice_w))
    full_strip = render_world(
        world,
        scale=1,
        markers=False,
        biome_overlay=False,
        material_texture=False,
    ).crop((left_x, 0, left_x + slice_w, world.shape[0]))

    grid = ImageDraw.Draw(full_strip, "RGBA")
    for x_off in range(0, slice_w, 160):
        grid.line((x_off, 0, x_off, full_strip.height), fill=(231, 237, 247, 24), width=1)
    for tile_y in range(0, world.shape[0], 100):
        grid.line((0, tile_y, slice_w, tile_y), fill=(231, 237, 247, 30), width=1)
    for tile_y, color in (
        (round(world.layers.world_surface * 0.67), (99, 211, 193, 210)),
        (world.layers.world_surface, (110, 215, 232, 225)),
        (world.layers.rock_layer, (228, 184, 92, 225)),
        (world.layers.underworld, (239, 98, 98, 225)),
    ):
        grid.line((0, tile_y, slice_w, tile_y), fill=color, width=2)

    viewport_h = 260
    max_top = full_strip.height - viewport_h
    # Strictly unique consecutive stops; top/bottom pauses use frame duration (no dupes).
    raw_down = [round(max_top * (0.5 - 0.5 * math.cos(math.pi * step / 21))) for step in range(22)]
    down: list[int] = []
    for pos in raw_down:
        if not down or pos != down[-1]:
            down.append(pos)
    positions = down + list(reversed(down[1:-1]))
    bottom_idx = len(down) - 1
    durations = [180] * len(positions)
    durations[0] = 760
    durations[bottom_idx] = 1150
    frames: list[Image.Image] = []

    for top in positions:
        tile_y = top + viewport_h // 2
        layer = _depth_name(world, tile_y)
        crop = full_strip.crop((0, top, slice_w, top + viewport_h))
        frames.append(
            add_title_bar(
                crop,
                layer,
                f"Depth {tile_y:04d}  |  1:1 native tiles (x = {left_x}..{left_x + slice_w})",
            )
        )

    _save_gif(
        frames,
        MEDIA / "depth_descent.gif",
        duration=durations,
        colors=255,
        disposal=1,
    )


def _spawn_heat_scores(world: GeneratedWorld) -> np.ndarray:
    """Normalized candidate-column mass; the plot is conditional on player eligibility."""
    return ground_candidate_mass(world).astype(np.float32) / 103.0


def _viridis(values: np.ndarray) -> np.ndarray:
    stops = np.array(
        (
            (0.00, 68, 1, 84),
            (0.25, 59, 82, 139),
            (0.50, 33, 145, 140),
            (0.75, 94, 201, 98),
            (1.00, 253, 231, 37),
        ),
        dtype=np.float32,
    )
    flat = np.clip(values, 0.0, 1.0).ravel()
    rgb = np.column_stack(
        tuple(np.interp(flat, stops[:, 0], stops[:, channel]) for channel in (1, 2, 3))
    )
    return rgb.reshape((*values.shape, 3)).astype(np.uint8)


def _max_pool(values: np.ndarray, factor: int) -> np.ndarray:
    height = values.shape[0] // factor * factor
    width = values.shape[1] // factor * factor
    return (
        values[:height, :width]
        .reshape(
            height // factor,
            factor,
            width // factor,
            factor,
        )
        .max(axis=(1, 3))
    )


def build_spawn_heatmap() -> None:
    world = _with_media_meteorite(_large_reference_world())
    scores = _spawn_heat_scores(world)
    pooled = _max_pool(scores, 3)
    # Gamma lift + bright viridis floor keeps cavern, Dungeon, Temple & Underworld floors legible.
    display = np.where(pooled > 0, 0.16 + 0.84 * np.power(pooled, 0.58), 0.0)
    heat = Image.fromarray(_viridis(display), mode="RGB").resize(
        (1400, 400),
        Image.Resampling.NEAREST,
    )
    base = render_world(
        world,
        scale=1,
        biome_overlay=False,
        markers=False,
        material_texture=False,
        desaturate_base=True,
    ).resize((1400, 400), Image.Resampling.NEAREST)
    alpha_arr = np.where(pooled > 0, np.clip(0.68 + display * 0.30, 0.68, 0.98), 0.0)
    alpha = Image.fromarray((alpha_arr * 255).astype(np.uint8)).resize(
        (1400, 400),
        Image.Resampling.NEAREST,
    )
    blended = Image.composite(heat, base, alpha)
    canvas = Image.new("RGB", (1560, 610), BG)
    canvas.paste(blended, (80, 94))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((79, 93, 1480, 494), outline="#263449", width=1)

    title = f"SPAWN HEAT MAP | {LARGE_WORLD_SEED.upper()}"
    title_font = font(22, bold=True)
    draw.text(
        ((canvas.width - draw.textlength(title, font=title_font)) / 2, 10),
        title,
        fill=TEXT,
        font=title_font,
    )
    subtitle = (
        "eligible ground-candidate column mass | desaturated terrain basemap | "
        "source-backed 2x3 clearance"
    )
    subtitle_font = font(13)
    draw.text(
        ((canvas.width - draw.textlength(subtitle, font=subtitle_font)) / 2, 42),
        subtitle,
        fill=MUTED,
        font=subtitle_font,
    )

    legend_y = 68
    gradient = np.linspace(0, 1, 260, dtype=np.float32)[None, :]
    gradient_image = Image.fromarray(_viridis(gradient), mode="RGB").resize((260, 12))
    canvas.paste(gradient_image, (650, legend_y))
    draw.text((603, legend_y - 2), "LOW", fill=MUTED, font=font(11, bold=True))
    draw.text((921, legend_y - 2), "HIGH", fill=MUTED, font=font(11, bold=True))

    lines = (
        "GROUND CANDIDATE MASS | 2 x 3 clearance | downward search up to 103 tiles",
        "Hypothetical off-screen player; eligible floor in range; no town, buffs or events",
        "Conditional geometry only: no NPC rate, population cap, enemy selection or sky spawns",
    )
    for index, line in enumerate(lines):
        draw.text(
            ((canvas.width - draw.textlength(line, font=font(12))) / 2, 514 + index * 23),
            line,
            fill=TEXT,
            font=font(12),
        )
    canvas.save(MEDIA / "spawn_heatmap.png", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MEDIA)
    parser.add_argument("--branding", action="store_true")
    parser.add_argument(
        "--only", nargs="+", choices=("world", "idle", "biomes", "containment", "depth", "spawn")
    )
    args = parser.parse_args()
    globals()["MEDIA"] = args.output.resolve()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if args.branding:
        build_icon()
    builders = {
        "world": build_world_media,
        "idle": build_idle_world_evolution,
        "biomes": build_biome_study,
        "containment": build_hazard_containment_animation,
        "depth": build_depth_descent,
        "spawn": build_spawn_heatmap,
    }
    for name, builder in builders.items():
        if args.only is None or name in args.only:
            print(f"Building {name}", flush=True)
            builder()
    print(f"Wrote TerraExplorer media to {MEDIA}", flush=True)


if __name__ == "__main__":
    main()
