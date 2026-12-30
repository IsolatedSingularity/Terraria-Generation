# Fidelity & Reference Index

**Current target:** Terraria **1.4.5.7 / Steam BuildID 24825745 / world format 325**  
**Roadmap:** [../ROADMAP.md](../ROADMAP.md)  
**Pre-implementation QA & invariants:** [../PRE_IMPLEMENTATION_QA.md](../PRE_IMPLEMENTATION_QA.md)

Use this index to separate **live operational guidance** from **historical September 2026 milestone reports**.

## Live Reference & Routing

| Document | Purpose |
|---|---|
| [START_HERE.md](START_HERE.md) | Retrieval queries for the ignored local `Game Reference/` 1.4.5.7 corpus |
| [TARGET_LOCK.json](TARGET_LOCK.json) | Pinned Windows 1.4.5.7 build hashes and ordinary Small configuration |
| [CANONICAL_SCHEMA.md](CANONICAL_SCHEMA.md) | Lossless 16-byte canonical cell representation for format-325 imports |
| [SOURCE_LOCATORS.json](SOURCE_LOCATORS.json) | Exact symbol signatures, AST spans, and SHA-256 hashes in 1.4.5.7 source |
| [PASS_REGISTRATION.json](PASS_REGISTRATION.json) | Static pass-registration sites from `WorldGen.AddPasses` |
| [packets/](packets/RNG.md) | Deep-dive source packets: [RNG](packets/RNG.md), [TILE_STATE](packets/TILE_STATE.md), [DUNGEON](packets/DUNGEON.md), [TEMPLE](packets/TEMPLE.md), [LIVING_TREES](packets/LIVING_TREES.md) |

## Historical Milestone Reports (September 2026 — Preserved for Evidence)

Read chronologically; later reports supersede earlier status claims (for example, the runtime oracle blocker in `BOOTSTRAP_REPORT.md` was resolved in `RUNTIME_ORACLE_REPORT.md`):

1. [BOOTSTRAP_REPORT.md](BOOTSTRAP_REPORT.md) & [COMPATIBILITY_GAPS.md](COMPATIBILITY_GAPS.md) — initial corpus retrieval and gap inventory.
2. [RUNTIME_ORACLE_REPORT.md](RUNTIME_ORACLE_REPORT.md) — verified native Terraria 1.4.5.7 server world generation and semantic determinism check.
3. [CANONICAL_IMPORT_REPORT.md](CANONICAL_IMPORT_REPORT.md) — lossless v325 importer and vanilla structure reference renders (`reference_renders/`).
4. [LIVING_TREES_REPLAY_REPORT.md](LIVING_TREES_REPLAY_REPORT.md) & [LIVING_TREES_OBJECT_PLACEMENT_REPORT.md](LIVING_TREES_OBJECT_PLACEMENT_REPORT.md) — `UnifiedRandom` validation and exact replay prefix up to `GrowLivingTree_MakePassage`.
5. [HIGH_FIDELITY_GENERATION_REPORT.md](HIGH_FIDELITY_GENERATION_REPORT.md) — first source-informed Small-world handler upgrade (`source_generation.py`, `spawn_opportunity.py`).
