# TerraExplorer architecture

TerraExplorer is a deterministic 2D world-generation laboratory with three
surfaces: Python API, CLI, and desktop GUI. All three drive the same pipeline
and pixel renderer.

```mermaid
flowchart LR
    C["WorldConfig"] --> P["TerraExplorerPipeline"]
    S["107 PassSpec entries"] --> P
    P --> R["Per-pass Blake2 RNG / UnifiedRandom"]
    R --> H["generation.py + source_generation.py"]
    F["terraexplorer/fidelity/* (product primitives)"] --> H
    H --> W["GeneratedWorld"]
    W --> A["Tile / wall / liquid / biome arrays"]
    W --> M["Metadata / structures / timings"]
    A --> V["Pixel renderer"]
    M --> V
    W --> N["NPZ / JSON"]
    W --> S2["simulations.py + spawn_opportunity.py"]
    S2 --> A
    V --> G["GUI"]
    V --> L["CLI PNG / GIF"]
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Immutable settings, dimensions, and stable seed conversion. |
| `tiles.py` | Simulation ID registry (`Tile`, `Wall`, `Liquid`, `Biome`) and visual styles. |
| `model.py` | Typed arrays, layer depths, structure markers, pass results. |
| `passes.py` | Public 107-step order, phases, fidelity labels, and handler routing. |
| `geometry.py` | Clipped ellipse and directed-walk primitives. |
| `generation.py` | Baseline pass handlers (used for Preview and non-overridden Small passes) plus `advance_biome_spread` and `apply_hardmode`. |
| `source_generation.py` | Source-informed Terraria 1.4.5.7 Small-world pass overrides (`SMALL_HANDLERS`) and `hardmode`. |
| `pipeline.py` | Pass ordering, per-pass RNG dispatch, events, cancellation scope, snapshots, timing. |
| `cancellation.py` | Thread-safe cooperative `ContextVar` cancellation check shared inside long passes. |
| `render.py` | Original pixel map, seamless zoomed `render_region`, fast `render_overview`, overlays, symbols, and PNG/GIF/NPZ/JSON exporters. |
| `simulations.py` | Deterministic containment and catastrophe experiments over copied state. |
| `spawn_opportunity.py` | Source-backed ground-candidate clearance and column-mass analysis. |
| `gui.py` | PySide6 desktop studio entry point (`terraexplorer-gui`) and `--smoke-test` hook. |
| `ui/` | Modular PySide6 / Qt studio: `window.py`, `minimap.py`, `viewport.py`, `timeline.py`, `panels.py`, `worker.py`, `theme.py`. |
| `cli.py` | Generate, pass inventory, benchmark, and GUI commands. |
| `fidelity/` | Shared product primitives **and** Terraria 1.4.5.7 oracle/import tooling (see ownership boundary below). |

## Ownership boundary: `terraexplorer/fidelity/`

`terraexplorer/fidelity/` contains both **active product dependencies** used by
default Small generation and **standalone oracle/import tooling**:

- **Active product dependencies (imported by `source_generation.py`):**
  - `fidelity/unified_random.py` (`UnifiedRandom`, `int32`)
  - `fidelity/living_trees.py` (`LivingTreesReplay`, subclassed by `_ProductTree`)
  - `fidelity/pass_snapshot.py` (`RAW_DTYPE`)
  - `fidelity/structures.py` (`components`)
- **Offline oracle, importer, and replay tooling (never called by procedural generation):**
  - `fidelity/wld325.py` (lossless format-325 `.wld` decoder)
  - `fidelity/world.py` (read-only canonical world wrapper)
  - `fidelity/render.py` (neutral/artistic crop renderer for imported `.wld` files)
  - `fidelity/object_placement.py` (strict object-placement replay helpers)

Do not move or delete `terraexplorer/fidelity/` as audit-only code without
decoupling `source_generation.py` first.

## Invariants

### Determinism and RNG ownership

`WorldConfig.seed_value` is a stable unsigned 32-bit value.

- **Default pipeline passes:** `pipeline.py` hashes `(seed_value, pass_name)`
  with BLAKE2s and passes an isolated NumPy `PCG64` generator to each handler.
- **Source-backed Small handlers (`terrain`, `dungeon`, `jungle_temple`, `living_trees`):**
  intentionally instantiate their own `UnifiedRandom(int32(seed_value))` stream
  from the normalized world seed rather than consuming the pipeline's NumPy
  stream. Both behaviors are deterministic and tested; do not silently convert
  one into the other without updating tests and [FIDELITY.md](FIDELITY.md).

### Data separation

`GeneratedWorld` stores `uint8` tile IDs, walls, liquid amounts, liquid kinds,
and biomes in distinct arrays plus an `int16` surface profile. A wall or liquid
can coexist with an air tile without overloading one integer registry.

### Honest pass accounting

All 107 entries always emit telemetry. Disabled phase passes remain in results
with an explanatory note. A pass with no unique grid operation is labeled
`documented`; shared/simplified logic is `approximated`.

### Thread ownership

Generation runs on a dedicated `QThread` off the Qt UI thread, and UI widgets
are touched strictly on the main thread. Cooperative cancellation is checked
both between passes and inside long `TileRunner` / cave loops via
`cancellation.check_cancelled()`, keeping stop latency well under a second.

## Extension path

To add or upgrade a modeled behavior:

1. Check [ROADMAP.md](ROADMAP.md), [PRE_IMPLEMENTATION_QA.md](PRE_IMPLEMENTATION_QA.md),
   and [fidelity/README.md](fidelity/README.md).
2. Implement the handler in `generation.py` or `source_generation.py` (for
   source-backed Small overrides) and register it in `passes.py`.
3. Add deterministic invariant tests (and multi-seed oracle comparisons where
   applicable) and update [FIDELITY.md](FIDELITY.md).
4. Avoid dependencies on render/GUI code from generation modules.

Visual reference screenshots are kept locally in gitignored
`local_references/screenshots/` and are never loaded by the runtime or shipped
in public clones. Legacy prototypes live under `archive/legacy/` and must never
be imported into `terraexplorer/`.
