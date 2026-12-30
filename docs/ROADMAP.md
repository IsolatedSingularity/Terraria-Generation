# TerraExplorer Roadmap

Target reference build: **Terraria 1.4.5.7 / Steam BuildID 24825745 / world format 325** (local ignored corpus under `Game Reference/`).

This roadmap converts TerraExplorer from an educational approximation with prototype UI and repository clutter into an accurate, source-backed 2D Terraria world-generation laboratory with a high-craft desktop studio and clean, true-aspect visuals.

## Locked Product Decisions

- **Legacy archives (`Engine/`, `Code/`, `Advanced/`, `Plots/`, `References/`):** consolidated under `archive/legacy/` to keep the root clean while keeping history browsable.
- **`terraforge/` compatibility shim:** removed from source, packaging, CLI entry points, and CI.
- **Visual references & `audit/` dumps:** Terraria gameplay screenshots moved out of tracked git to ignored `local_references/screenshots/`; throwaway ~2 GB capture/temp dumps pruned from `audit/` while preserving the 3 Small `.wld` oracle worlds and key verification manifests.
- **Desktop GUI stack (Phase 3):** upgrade from Tkinter to **PySide6 / Qt** for hi-DPI rendering, silky pan/zoom, dual-viewport framing, and crisp dark editorial styling.
- **README voice:** preserve the clear, evocative narrative prose while upgrading visuals, accuracy, and structural honesty.

---

## Phase 1 — Repository Hygiene, Integrity & Single Source of Truth ✅

**Status:** Completed and verified.

**Goal:** Repair local `.git` health, eliminate clutter and copyright hazards, enforce explicit ownership boundaries, and close P0 QA/CI blind spots before touching simulation code.

### Deliverables
- [x] **Git & local disk health:**
  - Restore the 2 missing `.git` blobs (`.gitignore` and `scripts/generate_media.py`) from verified matching working-tree SHA-1s and verify `git fsck` reports zero missing objects.
  - Prune ~2.06 GB of throwaway capture/temp dumps in `audit/` while keeping `audit/runtime-oracle-20260914/run-{1,2}/bootstrap-small.wld`, `audit/living-trees-replay-20260914/seed-{1,2,314159265}-control/bootstrap-small.wld`, `audit/canonical-import-20260914/original_fidelity_wld325.py`, and compact verification manifests.
  - Remove stale local caches (`build/`, `dist/`, `.agents/`).
- [x] **Root & tracked cleanup:**
  - Remove stray root Re-Logic tree sprite (`82db8becff6a10a-349599887.png`), stale prompts (`EXTRA RESOURCES; TERRARIA.md`, `Terraria_Fidelity_Plan_and_First_Agent_Task.md`), and tracked `.jenova-research/`.
  - Move `Engine/`, `Code/`, `Advanced/`, `Plots/`, and `References/` under `archive/legacy/` with a clear archive README.
  - Move tracked `docs/references/information/` gameplay screenshots to gitignored `local_references/screenshots/` and add `local_references/` to `.gitignore`.
  - Remove `terraforge/` package, its `pyproject.toml` wheel/script entries, `tests/test_compatibility.py`, and CI smoke step.
  - Delete unreferenced tracked media (`docs/media/fidelity.png`, `docs/media/terraexplorer_icon.png`, duplicate `docs/media/terraexplorer_logo.png`).
  - Remove dead Preview-era chart functions from `scripts/generate_media.py`.
- [x] **Documentation & P0 QA alignment:**
  - Add `docs/fidelity/README.md` indexing live truth vs historical September 2026 reports.
  - Update `docs/ARCHITECTURE.md`, `CONTRIBUTING.md`, `AGENTS.md`, `README.md`, `docs/FIDELITY.md`, `docs/VISUAL_FIDELITY.md`, `CHANGELOG.md`, `OPEN_PROBLEMS.md`, and `terraexplorer/fidelity/living_trees.py` to:
    - standardize on Terraria **1.4.5.7** (remove stale `1.4.5.6` references),
    - fix superseded spawn-heat descriptions in `docs/VISUAL_FIDELITY.md` and `CHANGELOG.md`,
    - explicitly document `source_generation.py`, `spawn_opportunity.py`, `terraexplorer/fidelity/` product-vs-audit ownership, and intentional `UnifiedRandom` stream resets (closing P0.1).
  - Split synthetic v325 parser/corruption/unknown-ID tests in `tests/test_canonical_import.py` away from the `audit/` fixture so clean CI always executes them without skipping (closing P0.2).
  - Add a product-dependency & RNG-ownership regression test in `tests/test_source_generation.py` (closing P0.1).

### Phase 1 Testing & QA Gate
- `git fsck --no-progress` reports **0 missing/corrupt objects**.
- `ruff check terraexplorer tests scripts packaging` passes with 0 errors.
- `ruff format --check terraexplorer tests scripts packaging` passes.
- `mypy terraexplorer` passes with 0 errors.
- `pytest --cov=terraexplorer --cov-fail-under=75` passes with synthetic v325 tests executing unconditionally (0 parser skips in clean CI) and local oracle tests passing.
- `python -m terraexplorer passes` CLI smoke test passes; `python -m build` produces clean wheel/sdist containing only `terraexplorer` (no `terraforge`, `archive/`, `audit/`, or `Game Reference/`).
- Link audit confirms no broken internal Markdown/image references in `README.md` and `docs/`.

---

## Phase 2 — High-Impact Terraria 1.4.5.7 Simulation Accuracy ✅

**Status:** Completed and verified (including refreshed true-aspect README figures for review).

**Goal:** Replace visually obvious approximations and broken infection mechanics with implementations verified directly against `Game Reference/` (Terraria 1.4.5.7) and compared against the 3 saved Small oracle worlds.

### Deliverables
- [x] **Expand simulation tile/wall registry (`terraexplorer/tiles.py` & `render.py`):**
  - Added biome-converted block variants: Ebonsand, Crimsand, Pearlsand; Corrupt/Crimson/Hallow Hardened Sand & Sandstone; Purple/Red/Pink Ice; Corrupt/Crimson Jungle Grass; Corrupt/Crimson Thorns; Blue/Green/Pink Dungeon Brick & walls, Cracked Dungeon Brick, Spikes, Wood, Giant Glowing Mushrooms.
  - Fixed the **Ocean sky-box bug** (`ocean_sand` now keeps sky above sea level as `Biome.SKY`, and `render_world` restricts biome tint to occupied/water cells).
- [x] **Source-accurate biome spread (`WorldGen.cs:71326-71681`, `hardUpdateWorld` + `SpreadGrass` + `Convert`):**
  - Removed `Tile.DIRT` from bulk stone conversion (buried Dirt, Snow, and Mud never convert to stone; exposed Dirt grows infected grass via `SpreadGrass`, and Evil grass sprouts thorny bushes).
  - Modeled `hardUpdateWorld`'s 50% re-roll chain, 2-tile Sunflower block, and real Chlorophyte behavior (active growth through Mud + `[-6, +6]` purification + `Next(-1, 4) < count` defense against Evil only).
  - Unified `simulations.py` containment lab on the same 1.4.5.7 spread engine.
- [x] **Source-backed Small-world passes (24 handlers in `source_generation.py`, up from 15):**
  1. **Dungeon:** Blue/Green/Pink styles, wide 45° sloped pyramid foundation mound, gothic twin-tower entrance & courtyard, winding descent shaft, and look-ahead labyrinth (~147k–177k support, height 699–750 vs oracle 115k–142k, height 738–845).
  2. **Underworld:** undulating Ash ceiling (`ceilings - 28 .. ceilings`) preserving cavern openings, hanging ash stalactites, ash bridge islands over lava basins, discrete Hellstone veins, and irregular multi-wing `HellFort` ruined towers (Underworld occupancy MAE dropped from 8.37 pp → **3.94 pp**).
  3. **Floating Islands & Cloud Lakes:** 3 drifting Cloud Islands + 1 water-filled Cloud Lake (`Floating lake`).
  4. **Aether (`ShimmerMakeBiome`):** true outer Jungle-side underground placement (`[0.87W, W-200]` / `[200, 0.13W]`) with jittered stone dome, hanging stalactites, recessed curved Shimmer basin, entry corridors, and Gem Trees.
  5. **Dunes & Surface Trees:** smooth wind-sculpted quadratic `DunesBiome` hills (zero spiky barcode jumps) and organic multi-height surface trees with branches and puffy canopies (with spawn clearance).
  6. **Minor biomes & Meteorite:** terraced `ShroomPatch` Glowing Mushroom caverns + Giant Mushrooms, angular Granite, stratified Marble, multi-lobe Jungle Hives, wall-clustered Spider Nests, chamfered thick-shell Jungle Temple, and `WorldGen.meteor` crater geometry (17–22 tile radius).
- [x] **P1 pipeline & CLI contract fixes (`PRE_IMPLEMENTATION_QA.md`):**
  - Assigned late structure-building passes semantically to `Phase.STRUCTURES` (P1.1).
  - Fixed CLI `--gif` to honor the requested scale/config instead of silently switching to Preview (P1.2) and labeled `--difficulty` metadata-only (P1.4).
  - Optimized Small-world generation from ~19–23s down to **6.5–7.0s** (3× speedup) (P1.8).
- [x] **Early visual preview refresh:** regenerated all 9 README plots/GIFs (`terraexplorer_generation.gif`, `terraexplorer_world.png`, `idle_*.gif`, `containment_lab.gif`, `biome_atlas.png`, `depth_descent.gif`, `spawn_heatmap.png`) at true native aspect ratios with non-crossing callouts and dark-slate heatmap basemap.

### Phase 2 Testing & QA Gate
- **Unit & mechanical invariants:** dedicated tests proving Dirt never converts to Ebonstone/Crimstone; Sand/Ice/Sandstone convert to exact infected variants; Sunflowers block within 2 tiles; Chlorophyte grows/defends Mud against evil (not Hallow); Ocean biome stays below horizon.
- **Multi-seed oracle benchmark (`scripts/validate_generation.py --oracle`):** compare across calibration seeds (`1, 2, 314159265`) *and* held-out seeds (`17, 99, 1337, 424242`) on depth-band occupancy MAE, Dungeon/Temple/Living Tree support bounds, cave connectivity, liquid coverage, and zero structure overlaps.
- **Determinism & buffer independence:** verify identical byte-for-byte arrays on repeated runs and zero shared memory across all 6 world buffers.
- **Full suite:** `ruff check`, `ruff format --check`, `mypy`, `pytest --cov=terraexplorer --cov-fail-under=80`.

---

## Phase 2.5 — Geological Micro-Fidelity, Procedural Pixel Art & Wide Biome Atlas ✅

**Status:** Completed and verified before Phase 3 GUI overhaul.

**Goal:** Eliminate flat single-color Dirt/Stone rendering, spherical ore approximations, and overly tight biome crops by porting Terraria 1.4.5.7's `TileRunner` veining, cavern Moss Caves, biome-distinct flora/micro-details, and original sprite-free `4 x 4` sub-tile pixel art with cave ambient occlusion.

### Deliverables
- [x] **Expanded natural-detail tile registry (`terraexplorer/tiles.py`, `spawn_opportunity.py`):**
  - Added `SLUSH`, regional cavern moss (`MOSS_GREEN/BLUE/RED/PURPLE`, mapped into `INFECTED_TILE_MAP`), `MOSS_GLOW`, `ICICLE`, biome-distinct wood/foliage (`BOREAL`, `PALM`, `MAHOGANY`, `EBONWOOD`, `SHADEWOOD`, `PEARLWOOD`), and `TORCH`.
- [x] **1.4.5.7 `TileRunner` geological deposits & Moss Caves (`terraexplorer/source_generation.py`, 36 Small handlers):**
  - Replaced spherical ellipse deposits with jagged L1-jittered `TileRunner` veins and fast vectorized micro-pockets across `sand_patches`, `rocks_in_dirt`, `dirt_in_rocks`, `clay`, `silt`, `slush`, `shinies` (`OresAndShinies`), `gems`, and Underworld `HELLSTONE`.
  - Ported `MossAndMossCaves` (`moss`): three horizontal cavern moss color zones clinging to air-exposed Stone plus two glowing Neon Moss Caves avoiding center spawn and major biomes.
  - Updated `lakes` to carve natural ores cleanly without floating ore artifacts in ponds.
- [x] **Biome-distinct flora, icicles & underground structure polish (`terraexplorer/source_generation.py`):**
  - Upgraded `planting_trees` and `coastal_plants` for conical Boreal pines, umbrella Rich Mahogany with hanging vines, curved coastal Palms, gnarled Ebonwood, bulbous Shadewood, teardrop Pearlwood, Floating Island oaks, and multi-arm Desert Saguaro cacti.
  - Added hanging 1–3 tile Ice Biome `ICICLE` spears + cavern `STALACTITE`s (`stalactites`), biome-matched Underground Cabins (`buried_chests`) with platforms, cobwebs, chests, and `TORCH` lights, plus warm interior torches in Dungeon, Jungle Temple, and Ruined Houses and faceted diamond Gem Trees in the Aether.
- [x] **Original procedural `4 x 4` sub-tile pixel art & cave AO (`terraexplorer/render.py`):**
  - Vectorized 4-variant `4 x 4` patterns for earth/pebbles, fractured stone strata, running-bond brick mortar, gleaming ore nuggets, crystalline gems, grass turf overhangs, wind-rippled sand, diagonal ice facets, wood bark/planks, dappled foliage, honeycomb hive, and transparent sub-pixel silhouettes (cobwebs, vines, torches, icicles, platforms).
  - Added 4-ring morphological **Cave Ambient Occlusion**, 4-neighbor directional bevels, depth-aware sky/cavern/Underworld backgrounds, and soft emissive glow halos around torches, lava, shimmer, glowing mushrooms, and neon moss.
- [x] **Wide 12-panel Biome Atlas & full README visual refresh (`scripts/generate_media.py`, `scripts/media_views.py`):**
  - Expanded `docs/media/biome_atlas.png` from 10 cramped `96 x 64` crops to **12 panoramic `180 x 115` cross-sections at 3px/tile** adding **Aether** and **Underworld** panels.
  - Regenerated and visually inspected all 9 README PNGs/GIFs with procedural pixel art & cave AO active.

### Phase 2.5 Testing & QA Gate
- Dedicated unit tests for `SLUSH` Snow-biome containment, regional & glowing Moss Caves, biome flora/icicles/cabins, sub-tile pixel variance inside uniform tiles, and Cave AO luminance gradient (`tests/test_source_generation.py`, `tests/test_render.py`).
- Oracle & held-out seed validation across seeds `1, 2, 314159265` + `17, 99, 1337, 424242`: overall depth-band MAE **3.14 pp**, Underworld MAE **3.94 pp**, zero structure overlaps, clear spawn on every seed.
- `ruff format --check`, `ruff check`, `mypy terraexplorer`, and full `pytest --cov=terraexplorer` green.

---

## Phase 3 — TerraExplorer Desktop Studio Overhaul (PySide6 / Qt) ✅

**Status:** Completed and verified.

**Goal:** Rebuild TerraExplorer's GUI into a crisp, high-craft scientific world-exploration studio designed around a 3.5:1 panoramic Terraria world with zero wasted void space.

### Deliverables
- [x] **PySide6 / Qt architecture (`terraexplorer/ui/` + `terraexplorer/gui.py`, `[gui]` optional extra included in `[dev]`/`[build]`, updated `packaging/terraexplorer.spec` & `scripts/build_windows.ps1`):**
  - **Dual-viewport widescreen layout (eliminates dead space):**
    - Top **full-width panoramic overview minimap** (`terraexplorer/ui/minimap.py`) at true `3.5:1` aspect ratio with interactive draggable amber camera reticle, dimmed surround, and clickable landmark markers (*Spawn, Dungeon, Jungle Temple, Aether, Living Trees, Floating Islands, Pyramid, Underworld*).
    - Primary **`QGraphicsView` detail viewport** (`terraexplorer/ui/viewport.py`) centered at crisp `2.5×` zoom with cursor-anchored smooth mousewheel zoom, click-and-drag pan, debounced world-locked `4 × 4` procedural pixel-art detail rendering (`render_region`), and instant landmark jump pills.
  - **Docked evolution timeline & toggleable drawers:**
    - Sleek bottom timeline scrubber (`terraexplorer/ui/timeline.py`) with Play/Pause/Step, pass name, phase, timing badge, and reversible bounce playback without stealing vertical map space.
    - Collapsible left Generation Controls drawer and collapsible right searchable 107-Pass Inspector & Telemetry drawer (`terraexplorer/ui/panels.py`).
  - **Design craft & taste:**
    - Cohesive dark obsidian/slate palette (`#0c0f14` base, `#131820` surface, `#1c2330` elevated controls, `1px #242d3d` hairlines, warm amber `#d99b43` accent) + polished light theme option (`terraexplorer/ui/theme.py`), custom vector-drawn checkboxes and combobox chevrons, tabular monospace readouts, and WCAG AA+ contrast everywhere.
    - Floating **hover tile HUD** showing live `(x, y)`, tile swatch/name, wall, biome, liquid amount, and depth layer without needing to click (with click-to-pin support).
- [x] **Fix P1 GUI defects (`PRE_IMPLEMENTATION_QA.md`):**
  - Split-comparison inspection maps left/right halves accurately to Previous vs Current worlds (including mismatched Preview vs Small scales) and cleanly handles divider hits (P1.3).
  - Export PNG / GIF / NPZ / JSON binds strictly to the displayed generated world's exact config/state, never silently regenerating from mutated widgets, with an `Unapplied edits` badge when controls diverge (P1.2).
  - Explicit metadata-only Difficulty labeling in controls and tooltips (P1.4).
  - Responsive worker cancellation (`QThread` + cooperative `cancellation.check_cancelled()` inside slow `TileRunner` / cave passes, `< 1 ms` mid-pass stop latency) + live process RSS and timing telemetry (P1.8).
- [x] **Headless/automated Qt screenshot capture (`scripts/capture_gui.py`):** deterministic offscreen PySide6 capture framing the studio at `1440 × 860` with zero dead void (`docs/media/gui.png`).

### Phase 3 Testing & QA Gate
- **Automated Qt GUI tests (`tests/test_gui.py`, `QT_QPA_PLATFORM=offscreen`):** 9 tests covering startup/theme toggle, full generation lifecycle & telemetry, cooperative cancellation & repeated runs, minimap-to-detail sync & landmark jumps, hover/click coordinate mapping in single and split-comparison modes (including Preview vs Small & divider exclusion), strict export state binding after control edits, non-ASCII/error export paths, and evolution timeline/inspector controls.
- **Visual QA inspection:** rendered and visually inspected Dark + Light studio captures at `1440 × 860` and `1280 × 720` confirming zero clipped labels, zero dead void, crisp contrast, vector checkmarks/chevrons, and clean alignment.
- **Packaging smoke test (P1.7):** built `dist/TerraExplorer.exe` (`56.57 MiB`) via PyInstaller and verified automated `--smoke-test` launch/generate/export/close (exit code 0, producing PNG, NPZ, JSON).
- **Full CI gates:** `ruff format --check`, `ruff check`, `mypy terraexplorer` (0 errors across 33 files), `uv build` wheel/sdist hygiene, and full `pytest --cov=terraexplorer` (**135 passed, 91.17% total coverage**, with Ubuntu offscreen Qt runtime libs configured in `.github/workflows/ci.yml`).

---

## Phase 4 — Rebuild README Visuals & Final Editorial Polish ✅

**Status:** Completed and verified.

**Goal:** Preserve the README's strong narrative prose while replacing every stretched, frozen, or cluttered visual with accurate, high-craft figures and automated media QA.

### Deliverables
- [x] **Hero generation animation (`docs/media/terraexplorer_generation.gif`):**
  - True `3.5:1` panoramic ratio (`1120 × 320` map inside `1120 × 376`, 34 real milestone frames) — **no 2× vertical stretch**.
  - Shared 255-color `FASTOCTREE` global palette + delta compositing (`disposal=1`): shrunk from `6.75 MB` / `3.37 MB` down to **`0.27 MB`** (well under `< 2.5 MB` budget) with vibrant Hallow pink & Shimmer violet preserved.
- [x] **Idle world evolution & containment lab GIFs:**
  - `idle_corruption.gif` (`0.30 MB`, `Ebon Spire` engulfing Desert dune around a buried Pyramid), `idle_crimson.gif` (`0.36 MB`, Crimson sweeping across the Aether dome), `idle_opposition.gif` (`0.39 MB`, Corruption vs Hallow colliding and locking across pure cavern stone), and `containment_lab.gif` (`0.38 MB`) powered by the Phase 2 `hardUpdateWorld` + `SpreadGrass` engine.
  - Tuned frontier selection & iteration pacing so **every frame shows visible active frontier progression** (`min_map_delta >= 1.3%` across all idle/containment transitions).
- [x] **Feature Distribution (`docs/media/terraexplorer_world.png`):**
  - 1D collision-free label solver + staggered orthogonal elbow tracks and well-separated lower-hemisphere anchors so **zero leader lines cross or overlap**.
  - Clear visual hierarchy (corner frames for hero landmarks; compact footer tally for repeated cabins/tracks/caves; no ocean sky-box artifact).
- [x] **Spawn Heat Map (`docs/media/spawn_heatmap.png`):**
  - Desaturated dark-slate terrain basemap underneath a bright, gamma-lifted viridis heat layer so underground cave, Dungeon, Temple, and Underworld spawn floors read immediately.
- [x] **Biome Atlas (`docs/media/biome_atlas.png`) & World Layers (`docs/media/depth_descent.gif`):**
  - 12 panoramic `180 × 115` biome cross-sections at `3px/tile` showcasing dunes, biome flora, mushroom caverns, Aether, Spider Nest, and Underworld details.
  - True-aspect `depth_descent.gif` (`1.92 MB`, 42 strictly unique frames with duration-encoded pauses, zero 3.47× vertical distortion and zero duplicate frames) smoothly panning a `1:1` vertical slice from Space to Underworld.
- [x] **README & desktop screenshot refresh:**
  - Refreshed PySide6 desktop studio screenshot (`docs/media/gui.png`, `1440 × 860`).
  - Kept README narrative prose sharp and removed stale caveats (`converted sand/ice IDs`, Tkinter / live desktop capture requirements) across `README.md`, `docs/VISUAL_FIDELITY.md`, `OPEN_PROBLEMS.md`, and `CHANGELOG.md`.

### Phase 4 Testing & QA Gate
- **Automated media QA validator (`scripts/qa_media.py` & `tests/test_media_qa.py`):**
  - Verifies every README asset exists, matches expected dimensions and native aspect ratio, stays well under file-size budgets (total GIF footprint cut `19.71 MB` → **`3.62 MB`**), has strictly positive map-region frame-to-frame pixel delta across all 6 animated GIFs, and reproduces byte-for-byte deterministically across back-to-back runs (`--determinism`).
- **Visual sign-off:** inspected every regenerated PNG and extracted GIF contact sheet at high resolution.
- **Final end-to-end release check:** full `ruff`, `mypy`, `pytest --cov=terraexplorer`, `uv build` wheel/sdist hygiene, Markdown/image link audit, and clean git health.
