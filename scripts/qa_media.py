"""Automated QA validator for TerraExplorer README visual assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEDIA = ROOT / "docs" / "media"


@dataclass(frozen=True, slots=True)
class AssetSpec:
    filename: str
    expected_size: tuple[int, int]
    max_mb: float
    min_frames: int = 1
    header_height: int = 0
    content_aspect: float | None = None
    aspect_tol: float = 0.02
    min_map_delta_pct: float = 0.0
    grid_2x2_headers: bool = False


MEDIA_SPECS: tuple[AssetSpec, ...] = (
    AssetSpec(
        filename="terraexplorer_generation.gif",
        expected_size=(1120, 376),
        max_mb=2.5,
        min_frames=30,
        header_height=56,
        content_aspect=3.5,
        min_map_delta_pct=0.008,
    ),
    AssetSpec(
        filename="terraexplorer_world.png",
        expected_size=(1560, 636),
        max_mb=1.5,
    ),
    AssetSpec(
        filename="idle_corruption.gif",
        expected_size=(960, 616),
        max_mb=2.5,
        min_frames=10,
        header_height=56,
        content_aspect=240 / 140,
        min_map_delta_pct=0.20,
    ),
    AssetSpec(
        filename="idle_crimson.gif",
        expected_size=(960, 616),
        max_mb=2.5,
        min_frames=10,
        header_height=56,
        content_aspect=240 / 140,
        min_map_delta_pct=0.20,
    ),
    AssetSpec(
        filename="idle_opposition.gif",
        expected_size=(960, 616),
        max_mb=2.5,
        min_frames=10,
        header_height=56,
        content_aspect=240 / 140,
        min_map_delta_pct=0.20,
    ),
    AssetSpec(
        filename="containment_lab.gif",
        expected_size=(968, 680),
        max_mb=2.5,
        min_frames=9,
        header_height=0,
        min_map_delta_pct=0.15,
        grid_2x2_headers=True,
    ),
    AssetSpec(
        filename="biome_atlas.png",
        expected_size=(1088, 2446),
        max_mb=2.5,
    ),
    AssetSpec(
        filename="depth_descent.gif",
        expected_size=(960, 316),
        max_mb=2.5,
        min_frames=36,
        header_height=56,
        content_aspect=960 / 260,
        min_map_delta_pct=1.0,
    ),
    AssetSpec(
        filename="spawn_heatmap.png",
        expected_size=(1560, 610),
        max_mb=1.5,
    ),
    AssetSpec(
        filename="gui.png",
        expected_size=(1440, 860),
        max_mb=1.5,
        content_aspect=1440 / 860,
    ),
    AssetSpec(
        filename="terraexplorer_readme_logo.png",
        expected_size=(240, 460),
        max_mb=0.5,
    ),
)


@dataclass(frozen=True, slots=True)
class AssetReport:
    filename: str
    size_mb: float
    dimensions: tuple[int, int]
    frames: int
    min_map_delta_pct: float | None
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _frame_map_delta_pct(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    spec: AssetSpec,
) -> float:
    """Measure changed pixel percentage strictly inside the map region (excluding title bars)."""

    if spec.grid_2x2_headers:
        height = prev_rgb.shape[0]
        mid_y = height // 2
        mask = np.ones(prev_rgb.shape[:2], dtype=bool)
        mask[:56, :] = False
        mask[mid_y : min(height, mid_y + 64), :] = False
        diff = np.any(prev_rgb != curr_rgb, axis=-1) & mask
        return float(diff.sum() / max(1, int(mask.sum())) * 100.0)

    a = prev_rgb[spec.header_height :]
    b = curr_rgb[spec.header_height :]
    return float(np.mean(np.any(a != b, axis=-1)) * 100.0)


def validate_asset(media_dir: Path, spec: AssetSpec) -> AssetReport:
    path = media_dir / spec.filename
    errors: list[str] = []
    if not path.is_file():
        return AssetReport(spec.filename, 0.0, (0, 0), 0, None, (f"Missing asset: {path}",))

    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    if size_mb > spec.max_mb:
        errors.append(f"Size {size_mb:.2f} MB exceeds {spec.max_mb:.2f} MB budget")

    with Image.open(path) as im:
        dims = (im.width, im.height)
        n_frames = int(getattr(im, "n_frames", 1))
        if dims != spec.expected_size:
            errors.append(f"Dimensions {dims} != expected {spec.expected_size}")
        if spec.content_aspect is not None:
            content_h = max(1, im.height - spec.header_height)
            actual_ar = im.width / content_h
            if abs(actual_ar - spec.content_aspect) > spec.aspect_tol:
                errors.append(
                    f"Content aspect {actual_ar:.3f} deviates from {spec.content_aspect:.3f}"
                )

        min_delta: float | None = None
        if spec.min_frames > 1:
            if n_frames < spec.min_frames:
                errors.append(f"Frame count {n_frames} < minimum {spec.min_frames}")
            prev_arr: np.ndarray | None = None
            deltas: list[float] = []
            for idx in range(n_frames):
                im.seek(idx)
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if prev_arr is not None:
                    deltas.append(_frame_map_delta_pct(prev_arr, arr, spec))
                prev_arr = arr
            if deltas:
                min_delta = min(deltas)
                stagnant = [i + 1 for i, pct in enumerate(deltas) if pct < spec.min_map_delta_pct]
                if stagnant:
                    errors.append(
                        f"Stagnant/frozen map frames {stagnant} "
                        f"(min delta {min_delta:.3f}% < {spec.min_map_delta_pct:.3f}%)"
                    )

    return AssetReport(spec.filename, size_mb, dims, n_frames, min_delta, tuple(errors))


def validate_media_directory(
    media_dir: Path = DEFAULT_MEDIA,
    *,
    readme_path: Path | None = ROOT / "README.md",
) -> tuple[list[AssetReport], list[str]]:
    reports = [validate_asset(media_dir, spec) for spec in MEDIA_SPECS]
    extra_errors: list[str] = []

    seeds_path = media_dir / "biome_seeds.json"
    if not seeds_path.is_file():
        extra_errors.append(f"Missing seed registry: {seeds_path}")
    else:
        data = json.loads(seeds_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or len(data) != 12:
            extra_errors.append(f"biome_seeds.json must define 12 biome panels (found {len(data)})")

    if readme_path is not None and readme_path.is_file():
        text = readme_path.read_text(encoding="utf-8")
        referenced: set[str] = set()
        for match in re.finditer(r"docs/media/([A-Za-z0-9_.-]+)", text):
            referenced.add(match.group(1))
        for name in sorted(referenced):
            if not (media_dir / name).is_file():
                extra_errors.append(f"README references missing media asset: docs/media/{name}")

    return reports, extra_errors


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_determinism(groups: tuple[str, ...] = ("spawn", "depth")) -> list[str]:
    """Regenerate selected media groups twice and assert byte-for-byte reproducibility."""

    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="terraexplorer-media-det-") as tmp:
        run_a = Path(tmp) / "run_a"
        run_b = Path(tmp) / "run_b"
        for dest in (run_a, run_b):
            cmd = [
                sys.executable,
                "-m",
                "scripts.generate_media",
                "--output",
                str(dest),
                "--only",
                *groups,
            ]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                errors.append(f"Determinism run failed ({dest.name}): {proc.stderr.strip()}")
                return errors

        files_a = sorted(p.name for p in run_a.iterdir() if p.is_file())
        files_b = sorted(p.name for p in run_b.iterdir() if p.is_file())
        if files_a != files_b:
            errors.append(f"Mismatched output file sets: {files_a} vs {files_b}")
            return errors
        for name in files_a:
            if _file_sha256(run_a / name) != _file_sha256(run_b / name):
                errors.append(f"Non-deterministic output across back-to-back runs: {name}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate TerraExplorer README media assets.")
    parser.add_argument("--media-dir", type=Path, default=DEFAULT_MEDIA)
    parser.add_argument(
        "--determinism",
        nargs="*",
        default=None,
        help="Optionally verify back-to-back deterministic regeneration for the given groups "
        "(default: spawn depth).",
    )
    args = parser.parse_args(argv)

    reports, extra_errors = validate_media_directory(args.media_dir)
    failures: list[str] = list(extra_errors)

    print(f"{'Asset':<34} {'Size':>8}  {'Dims':<11} {'Frames':>6}  {'MinDelta%':>9}  Status")
    print("-" * 82)
    for rep in reports:
        delta_s = f"{rep.min_map_delta_pct:.3f}%" if rep.min_map_delta_pct is not None else "n/a"
        dim_s = f"{rep.dimensions[0]}x{rep.dimensions[1]}"
        status = "PASS" if rep.ok else "FAIL"
        print(
            f"{rep.filename:<34} {rep.size_mb:6.2f}MB  {dim_s:<11} {rep.frames:6d}  "
            f"{delta_s:>9}  {status}"
        )
        for err in rep.errors:
            failures.append(f"{rep.filename}: {err}")

    if args.determinism is not None:
        groups = tuple(args.determinism) if args.determinism else ("spawn", "depth")
        print(f"\nChecking back-to-back determinism for groups: {', '.join(groups)}...")
        det_errors = verify_determinism(groups)
        failures.extend(det_errors)
        if not det_errors:
            print("Determinism check: PASS (byte-for-byte identical)")

    if failures:
        print("\nMedia QA failures:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\nAll media QA checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
