"""Lossless import, native state retention and source-derived extraction/render tests.

Synthetic format-325 parser, unknown-ID, malformed-file and render-provenance
tests execute unconditionally in clean CI without any local ``audit/`` fixture.
Genuine-oracle assertions remain gated on the ignored local runtime oracle.
"""

import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from scripts import fidelity_wld325 as audit_reader
from scripts.render_vanilla_references import CELL_HASH
from terraexplorer.fidelity import wld325
from terraexplorer.fidelity.render import fallback_color, render_crop
from terraexplorer.fidelity.structures import components, extract_structures, statistics
from terraexplorer.fidelity.world import CELL_DTYPE, import_world

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "audit/runtime-oracle-20260914/run-1/bootstrap-small.wld"


def _net_string(value: str) -> bytes:
    data = value.encode("utf-8")
    length = len(data)
    prefix = bytearray()
    while length >= 128:
        prefix.append((length & 127) | 128)
        length >>= 7
    prefix.append(length)
    return bytes(prefix) + data


def _build_synthetic_v325_world(
    *,
    width: int = 4200,
    height: int = 1200,
    importance_count: int = 60001,
    important_ids: tuple[int, ...] = (60000,),
    column_bytes: bytes | None = None,
) -> tuple[bytes, int]:
    """Build a self-contained valid v325 Small .wld file using zero game assets."""
    name = "SyntheticSmall"
    world_id = 123456
    bits = bytearray((importance_count + 7) // 8)
    for tile_id in important_ids:
        bits[tile_id // 8] |= 1 << (tile_id % 8)

    header = bytearray()
    header += _net_string(name)
    header += _net_string("42")
    header += struct.pack("<Q", 1395864371201)
    header += bytes(range(16))  # uuid
    header += struct.pack("<i", world_id)
    dims_offset_in_header = len(header) + 16  # after left, right, top, bottom
    header += struct.pack("<7i", 0, width * 16, 0, height * 16, height, width, 0)
    header += struct.pack("<9?", *([False] * 9))
    header += struct.pack("<qqB", 0, 0, 0)
    header += b"\x00" * (17 * 4)
    header += struct.pack("<ii", width // 2, 230)
    header += struct.pack("<ddd", 337.0, 469.0, 13500.0)
    header += struct.pack("<?i??ii?", True, 0, False, False, 740, 208, False)
    header += b"\x00" * 20
    header += struct.pack("<Bi?", 0, 0, False)
    manifest = {
        "GenPassResults": [
            {
                "Name": "Terrain",
                "DurationMs": 1,
                "RandNext": 0,
                "Hash": 0,
                "Skipped": False,
            }
        ],
        "Version": "v1.4.5.7",
        "GitSHA": "",
        "FinalHash": 0,
    }
    header += _net_string(json.dumps(manifest, separators=(",", ":")))

    if column_bytes is None:
        # Empty air cell repeated `height` times via 16-bit RLE (repeat = height - 1).
        column_bytes = bytes([0x80]) + struct.pack("<h", height - 1)
    tiles = column_bytes * width
    footer = struct.pack("<?", True) + _net_string(name) + struct.pack("<i", world_id)
    sections = [bytes(header), tiles] + [b"\x00"] * 8 + [footer]

    preamble_prefix = b"relogic\x02" + struct.pack("<IQ", 1, 0)
    header_start = 4 + len(preamble_prefix) + 2 + 44 + 2 + len(bits)
    pointers = []
    cursor = header_start
    for section in sections:
        pointers.append(cursor)
        cursor += len(section)
    preamble = preamble_prefix + struct.pack("<h11iH", 11, *pointers, importance_count) + bits
    data = struct.pack("<i", 325) + preamble + b"".join(sections)
    return data, header_start + dims_offset_in_header


@pytest.fixture(scope="module")
def world():
    if not FIXTURE.exists():
        pytest.skip("Local genuine oracle fixture unavailable; no replacement world generated")
    return import_world(FIXTURE)


# ---------------------------------------------------------------------------
# Always-runnable synthetic format-325 parser & render tests (clean CI gate)
# ---------------------------------------------------------------------------


def test_single_decoder_identity():
    assert audit_reader.decode_tiles is wld325.decode_tiles
    assert audit_reader.read_world is wld325.read_world


def test_connected_components_no_row_wrap():
    mask = np.array([[False, True], [True, False]])
    assert len(components(mask)) == 2
    assert len(components(mask, diagonal=True)) == 1


def test_native_unknown_high_ids_and_all_fields_round_trip(tmp_path):
    # Self-contained synthetic serializer fixture; runs in clean CI with no audit/ data.
    raw = bytes([0xBF, 0x5F, 0xFF, 0x1E])
    raw += struct.pack("<HhhBBBBBh", 60000, -32768, 32767, 31, 50000 & 255, 30, 0, 50000 >> 8, 1199)
    data, _ = _build_synthetic_v325_world(
        importance_count=60001,
        important_ids=(60000,),
        column_bytes=raw,
    )
    path = tmp_path / "synthetic-native-ids.wld"
    path.write_bytes(data)
    imported = import_world(path)
    assert imported.original_bytes() == data
    assert imported.cells.dtype == CELL_DTYPE and CELL_DTYPE.itemsize == 16
    with pytest.raises(ValueError):
        imported.cells[0, 0]["tile"] = 1
    with pytest.raises(ValueError):
        imported.cells.setflags(write=True)
    expected = (1, 60000, 50000, -32768, 32767, 31, 30, 4, 0, 5, 63, 30)
    assert tuple(imported.cells[0, 0]) == expected
    assert tuple(imported.cells[-1, -1]) == expected
    assert imported.frame_saved.all()
    assert (imported.slope == 4).all() and not imported.half_block.any()
    assert imported.cell_bytes == wld325.CELL.pack(*expected) * 5040000
    image, provenance = render_crop(imported, (0, 0, 3, 3), scale=4, title="Synthetic test")
    assert provenance["unsupported_active_tile_ids"] == [60000]
    assert provenance["unsupported_wall_ids"] == [50000]
    assert image.size[0] >= 12
    assert fallback_color(60000) != fallback_color(60001)


@pytest.mark.parametrize("kind", ["version", "dimensions", "pointers", "importance", "truncated"])
def test_malformed_file_rejected(tmp_path, kind):
    base, dims_offset = _build_synthetic_v325_world()
    data = bytearray(base)
    if kind == "version":
        struct.pack_into("<i", data, 0, 324)
    elif kind == "dimensions":
        struct.pack_into("<i", data, dims_offset + 4, 0)  # maxTilesX
    elif kind == "pointers":
        struct.pack_into("<i", data, 30, 1)
    elif kind == "importance":
        struct.pack_into("<H", data, 70, 0)
    else:
        del data[-5:]
    path = tmp_path / f"{kind}.wld"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        import_world(path)


def test_synthetic_render_uses_imported_bytes_without_generation(tmp_path, monkeypatch):
    from terraexplorer.pipeline import TerraExplorerPipeline

    def forbidden(*args, **kwargs):
        raise AssertionError("Procedural world generation invoked")

    monkeypatch.setattr(TerraExplorerPipeline, "generate", forbidden)
    data, _ = _build_synthetic_v325_world()
    path = tmp_path / "synthetic-render.wld"
    path.write_bytes(data)
    imported = import_world(path)
    bbox = (735, 200, 747, 216)
    a, proof = render_crop(imported, bbox, scale=4, title="Synthetic provenance test")
    b, proof_b = render_crop(imported, bbox, scale=4, title="Synthetic provenance test")
    assert a.tobytes() == b.tobytes() and proof == proof_b
    expected = imported.cells[200:216, 735:747].T.copy().tobytes()
    assert proof["crop_cell_sha256"] == hashlib.sha256(expected).hexdigest()
    assert proof["source_cells_sha256"] == imported.semantic_sha256
    with pytest.raises(TypeError):
        render_crop(object(), bbox)


# ---------------------------------------------------------------------------
# Local genuine-oracle fixture tests (gated on ignored audit/ world)
# ---------------------------------------------------------------------------


def test_oracle_exact_stream_and_metadata(world):
    assert world.cells.shape == (1200, 4200) and world.cells.size == 5040000
    assert world.metadata["version"] == 325
    assert world.metadata["game_mode"] == 0 and not world.metadata["crimson"]
    assert world.semantic_sha256 == CELL_HASH
    assert world.cells.T.copy().tobytes() == world.cell_bytes
    assert world.original_bytes() == FIXTURE.read_bytes()


def test_independent_historical_decoder_field_equivalence(world):
    snapshot = ROOT / "audit/canonical-import-20260914/original_fidelity_wld325.py"
    if not snapshot.exists():
        pytest.skip("Pre-promotion local decoder snapshot unavailable")
    spec = importlib.util.spec_from_file_location("historical_reader", snapshot)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_report, old_cells, *_ = old.read_world(FIXTURE)
    assert bytes(old_cells) == world.cell_bytes
    old_view = np.frombuffer(old_cells, CELL_DTYPE).reshape(4200, 1200).T
    for name in CELL_DTYPE.names:
        assert np.array_equal(old_view[name], world.cells[name]), name
    assert old_report["canonical_cells_sha256"] == world.semantic_sha256


def test_deterministic_fresh_import_and_extraction(world):
    second = import_world(FIXTURE)
    assert second.cell_bytes == world.cell_bytes
    a, rejected = extract_structures(world)
    b, rejected_b = extract_structures(second)
    assert rejected == rejected_b
    assert len(a) == 3
    for first, last in zip(a, b, strict=True):
        assert first.bbox == last.bbox
        assert np.array_equal(first.indices, last.indices)
        left, top, right, bottom = first.bbox
        assert 0 <= left < right <= 4200 and 0 <= top < bottom <= 1200
        assert statistics(world, first) == statistics(second, last)
    assert [s.bbox for s in a] == [
        (500, 108, 891, 846),
        (2593, 462, 2799, 655),
        (549, 140, 628, 379),
    ]
    tree = statistics(world, a[-1])
    assert len(tree["stem_analysis"]["stems"]) == 2
    assert (
        sum(s["associated_support_cells"] for s in tree["stem_analysis"]["stems"])
        == tree["support_cells"]
    )


def test_render_uses_imported_bytes_without_generation(world, monkeypatch):
    from terraexplorer.pipeline import TerraExplorerPipeline

    def forbidden(*args, **kwargs):
        raise AssertionError("Procedural world generation invoked")

    monkeypatch.setattr(TerraExplorerPipeline, "generate", forbidden)
    bbox = (735, 200, 747, 216)
    a, proof = render_crop(world, bbox, scale=4, title="Provenance test")
    b, proof_b = render_crop(world, bbox, scale=4, title="Provenance test")
    assert a.tobytes() == b.tobytes() and proof == proof_b
    expected = world.cells[200:216, 735:747].T.copy().tobytes()
    assert proof["crop_cell_sha256"] == hashlib.sha256(expected).hexdigest()
    assert proof["source_cells_sha256"] == CELL_HASH


def test_regression_statistics_artifact(world):
    path = ROOT / "docs/fidelity/reference_renders/structure_statistics.json"
    if not path.exists():
        pytest.skip("Reference artifact has not yet been exported")
    recorded = json.loads(path.read_text())
    structures, rejected = extract_structures(world)
    measured = json.loads(json.dumps([statistics(world, s) for s in structures]))
    assert measured == recorded["structures"]
    assert json.loads(json.dumps(rejected)) == recorded["rejected_material_components"]
