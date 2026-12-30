# Changelog

All notable project changes are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Rebuilt and compressed all README animations with a shared 255-color
  `FASTOCTREE` global palette and delta compositing (`disposal=1`), slashing
  total animated GIF size from `19.7 MB` to `< 4.5 MB` (every GIF well under
  the `2.5 MB` budget) with zero palette flicker. Upgraded `terraexplorer_world.png`
  with staggered non-overlapping elbow callouts, lifted underground cavern
  legibility in `spawn_heatmap.png`, replaced duplicate pause frames in
  `depth_descent.gif` with duration-paced unique frames, switched
  `idle_corruption.gif` to an active multi-material frontier (`Ebon Spire`),
  and added automated media QA validation (`scripts/qa_media.py`,
  `tests/test_media_qa.py`) covering size budgets, native aspect ratios,
  map-region motion deltas, and back-to-back determinism.
- Rebuilt the desktop application from Tkinter to a modular **PySide6 / Qt
  Desktop Studio** (`terraexplorer/ui/` + `terraexplorer/gui.py`, optional
  `[gui]` extra) featuring a full-width true-aspect `3.5:1` panoramic overview
  minimap with draggable camera reticle and clickable landmark pins, a
  cursor-anchored zoomable detail viewport with on-demand `4 x 4` procedural
  pixel art (`render_region`), floating live hover tile HUD, landmark jump
  pills, docked reversible evolution timeline, collapsible Generation Controls
  and searchable 107-Pass Inspector drawers, and Dark/Light themes.
- Added thread-safe cooperative mid-pass cancellation (`terraexplorer/cancellation.py`),
  fast panoramic `render_overview`, strict active-world PNG/GIF/NPZ/JSON export
  binding after sidebar edits (P1.2), accurate Split-comparison hover/click
  coordinate mapping across mismatched Preview/Small scales and divider exclusion
  (P1.3), explicit metadata-only Difficulty labeling (P1.4), live process RSS
  telemetry (P1.8), offscreen Qt GUI tests and screenshot capture, and an
  automated Windows PyInstaller EXE `--smoke-test` check (P1.7).
- Replaced the landmark atlas with an annotated `4200 x 1200` Feature
  Distribution world and expanded the README hero with missing biome,
  minibiome, track, cave, and visualization-only Meteorite milestones.
- Rebuilt Biomes as ten equal-size, seed-optimized crops covering Forest, Snow,
  Desert, Jungle, both world evils, Glowing Mushroom, Meteorite, Underground
  Ocean, and Spider Nest, with reproducible seed metadata.
- Restored Hazard Containment Strategies as four independently seeded animated
  studies, each using a distinct hazard layout and intervention.
- Reworked World Layers with five named layers, a light grid, render-only
  vertical exaggeration, complete world features, and depth-only subtitles.
- Replaced the landscape, cave, and ore diagnostics with a viridis Spawn Heat
  Map measuring conditional ground-candidate column mass (2×3 floor clearance,
  103-tile downward search cap, and lava/deep-liquid exclusions; no fabricated
  biome/light/housing multipliers).
- Added bounded Glowing Mushroom, Granite, Marble, Hive, and Underground Ocean
  markers; modeled the one-in-three Dungeon-side water-filled Ocean cave; and
  made the pinned local 1.4.5.7 corpus and public wiki rules authoritative over
  conflicting reference visuals.
- Consolidated legacy research archives (`Engine/`, `Code/`, `Advanced/`,
  `Plots/`, `References/`) under `archive/legacy/`, removed the deprecated
  `terraforge` compatibility wrapper, moved Terraria gameplay screenshots out of
  tracked git into ignored `local_references/screenshots/`, and added
  `docs/ROADMAP.md` and `docs/fidelity/README.md`.
- Replaced the same-seed static comparison with three full-width Idle World
  Evolution animations using distinct seeds and unchecked Corruption, Crimson,
  and Corruption-versus-Hallow scenarios.
- Added a light-brown native Windows title bar, darkened and reduced the tree
  logo, and rebuilt the Getting Started screenshot.
- Reworked the README into an equation, code, interpretation, and figure
  narrative while removing the obsolete Biome Evolution and catastrophe
  sections.
- Corrected Floating Island, Dungeon, Pyramid, Aether, Jungle Temple, and
  Underworld landmark generation, including the public `Ruined house` marker.
- Added deterministic biome-containment and meteor/granular/four-liquid
  catastrophe laboratories with generated README animations and tests.
- Replaced legacy README plots with clean active-runtime diagnostics, used
  Preview-world landmark crops, retained the full Small-world overview, and
  removed the logo's README-only bottom gap.
- Standardized every README diagram except the full biome overview on actual
  `240 x 140` Preview-world renders or exact crops, including containment,
  catastrophe, depth, landscape, cave, ore, benchmark, and fidelity media.
- Reworked containment to spread through generated terrain, replaced the
  catastrophe rectangle with irregular connected cave pools, and documented
  the public landscape rules and remaining simulation problems.
- Normalized README section titles, moved flavor text into subtitles, and
  refreshed fidelity and open-problem documentation.
- Renamed the supported product and package from TerraForge to TerraExplorer,
  with compatibility aliases for existing imports and console commands.
- Expanded modeled world generation with Underworld Ruined Houses and Hellforges,
  floating-island houses and waterfalls, spreading evil and Hallow, a buried
  Pyramid, a multi-level Jungle Temple, Shimmer, and a stronger Dungeon facade.
- Added a 26-stop GUI evolution rail with reversible playback, widened the map
  workspace, narrowed the log, and recaptured the complete desktop window.
- Rebuilt README media around a controlled same-seed comparison, landmark and
  biome atlases, a biome-spread animation, and a deeper `4200 x 1200` descent.
- Removed the repository license. No license is now granted and all rights are
  reserved.
- Replaced the shared-runner-sensitive 1.5-second test with a runaway-regression
  guard, and moved both workflows to the Node 24-based official actions.
- Changed the workshop fit mode to fill and center the map table, reshaped the
  Temple into an asymmetric stepped complex, deepened and varied the Underworld
  lava terrain, and moved the descent study to the snowy Dungeon coast.
- Replaced the project emblem with a transparent mechanical pixel-tree icon
  based on the supplied silhouette reference.
- Restyled the desktop app as a brass-and-iron world forge and refreshed its
  README screenshot.
- Added a six-biome terrain study and animated surface-to-Underworld descent,
  and restored the three-world comparison to the README.
- Reworked the README with fewer lists, no benchmark or fidelity scorecards,
  clearer project scope, and restrained Terraria-inspired easter eggs.
- Corrected stale legacy-reference documentation and removed duplicate ignore
  rules.

## [1.0.0] - 2026-07-21

### Added

- TerraExplorer package with a deterministic, named 107-pass pipeline.
- Canonical tile, wall, liquid, and biome registries with separate NumPy arrays.
- Preview and Small world sizes, both evil types, alternate ores, biome caves,
  structures, liquids, and an optional Hardmode V transformation.
- Progress, timings, cancellation, snapshot callbacks, phase controls, and
  pass-level fidelity metadata.
- Original pixel renderer, map symbols, mechanical-tree brand, PNG/GIF/NPZ/JSON
  exports, and reproducible README media.
- Lightweight Tk desktop GUI with inspection, overlays, comparisons, telemetry,
  exports, and dark/light interfaces.
- CLI, test suite, Windows/Ubuntu CI, Python package build, and Windows executable
  release workflow.
- Contributor guide, architecture, fidelity, and benchmark documentation.

### Changed

- Corrected the pass count from 103 to the 107-step public 1.4.4.9 list.
- Replaced source-fidelity claims with explicit modeled/approximated/documented
  labels.
- Reduced core dependencies to NumPy and Pillow; legacy plot dependencies moved
  to an optional extra.

### Deprecated

- `Engine/`, `Code/`, and `Advanced/` are retained only as a legacy research
  archive. New work should target `terraexplorer/`.
