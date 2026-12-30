# Contributing to TerraExplorer

Thanks for improving the generator. Changes are easiest to review when they
preserve determinism, keep fidelity claims explicit, and include a focused
test.

## Local setup

```bash
python -m pip install -e ".[dev,build]"
pytest
ruff check terraexplorer tests scripts packaging
ruff format --check terraexplorer tests scripts packaging
mypy terraexplorer
```

Use Python 3.11 or newer. The core must stay usable with only NumPy and Pillow;
large visualization dependencies belong in the `legacy` optional extra.

## Generation changes

- Add or change baseline handlers in `terraexplorer/generation.py`, or add
  source-backed Terraria 1.4.5.7 Small-world overrides in
  `terraexplorer/source_generation.py`.
- Register passes in `terraexplorer/passes.py` with an honest `modeled`,
  `approximated`, or `documented` label.
- Keep RNG deterministic and local: default handlers consume only the RNG
  passed by the pipeline, while source-backed Small handlers (`terrain`,
  `dungeon`, `jungle_temple`, `living_trees`) intentionally reset a local
  `UnifiedRandom(int32(world.config.seed_value))` stream. Never touch global
  NumPy or Python random state.
- Keep tile, wall, liquid, and biome data in their separate arrays.
- Add deterministic tests for the visible invariant, not one exact screenshot.
- Update `docs/FIDELITY.md` and `docs/ARCHITECTURE.md` when pass status or
  ownership boundaries change.

## Visual and branding changes

Do not add Terraria sprites, ripped tilesheets, logos, or other copyrighted
game assets. TerraExplorer's renderer and metal-tree identity must remain
original. Run `python -m scripts.generate_media` after meaningful visual or
performance changes; only commit media that the README uses.

## Pull requests

Keep a pull request scoped to one coherent change. Explain behavioral impact,
fidelity status changes, benchmark impact, and the validation commands run.
CI must pass on Windows and Ubuntu before release packaging can run.
