"""Background QThread generation worker, PIL-to-QPixmap bridge, and memory telemetry."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from PySide6 import QtCore, QtGui

from terraexplorer.cancellation import GenerationCancelledError, check_cancelled
from terraexplorer.config import WorldConfig, WorldScale
from terraexplorer.model import GeneratedWorld
from terraexplorer.pipeline import PassEvent, TerraExplorerPipeline
from terraexplorer.render import (
    GENERATION_MILESTONES,
    render_overview,
    render_world,
    save_generation_gif,
)


def pil_to_qimage(image: Image.Image) -> QtGui.QImage:
    """Convert a PIL Image to an owned RGB888 QImage without dangling buffers."""

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    raw = rgb.tobytes("raw", "RGB")
    qimg = QtGui.QImage(
        raw,
        rgb.width,
        rgb.height,
        rgb.width * 3,
        QtGui.QImage.Format.Format_RGB888,
    )
    return qimg.copy()


def pil_to_qpixmap(image: Image.Image) -> QtGui.QPixmap:
    """Convert a PIL Image to a QPixmap safely on the GUI thread."""

    return QtGui.QPixmap.fromImage(pil_to_qimage(image))


def process_rss_mib() -> float:
    """Return current process resident set size in MiB without extra dependencies."""

    if sys.platform == "win32":
        try:
            import ctypes
            import ctypes.wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            get_current = ctypes.windll.kernel32.GetCurrentProcess  # type: ignore[attr-defined]
            get_current.restype = ctypes.wintypes.HANDLE
            get_mem = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
            get_mem.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.wintypes.DWORD,
            ]
            get_mem.restype = ctypes.wintypes.BOOL

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = get_current()
            if get_mem(handle, ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / (1024.0 * 1024.0)
        except (AttributeError, OSError):
            return 0.0
    try:
        with open("/proc/self/statm", encoding="utf-8") as handle:
            resident_pages = int(handle.read().split()[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return (resident_pages * page_size) / (1024.0 * 1024.0)
    except (OSError, ValueError, AttributeError):
        return 0.0


@dataclass(frozen=True, slots=True)
class EvolutionFrame:
    pass_index: int
    name: str
    phase: str
    elapsed_ms: float
    image: QtGui.QImage


@dataclass(frozen=True, slots=True)
class GenerationPayload:
    generation_id: int
    world: GeneratedWorld
    frames: tuple[EvolutionFrame, ...]
    overview_image: QtGui.QImage
    base_image: QtGui.QImage
    total_seconds: float
    peak_rss_mib: float


class GenerationWorker(QtCore.QObject):
    """Runs TerraExplorerPipeline on a background QThread with cooperative cancel."""

    progress = QtCore.Signal(int, object)  # generation_id, PassEvent
    finished = QtCore.Signal(object)  # GenerationPayload
    cancelled = QtCore.Signal(int, float)  # generation_id, cancel_latency_ms
    failed = QtCore.Signal(int, str)  # generation_id, error_message

    def __init__(
        self,
        generation_id: int,
        config: WorldConfig,
        cancel_event: threading.Event,
        *,
        biome_overlay: bool = False,
        layer_lines: bool = True,
        markers: bool = True,
    ) -> None:
        super().__init__()
        self.generation_id = generation_id
        self.config = config
        self.cancel_event = cancel_event
        self.biome_overlay = biome_overlay
        self.layer_lines = layer_lines
        self.markers = markers
        self._cancel_requested_at: float | None = None

    def mark_cancel_requested(self) -> None:
        if self._cancel_requested_at is None:
            self._cancel_requested_at = time.perf_counter()
        self.cancel_event.set()

    @QtCore.Slot()
    def run(self) -> None:
        started = time.perf_counter()
        peak_rss = process_rss_mib()
        milestones = set(GENERATION_MILESTONES)
        if not self.config.hardmode:
            milestones.discard("Hardmode V Transformation")
        frames: list[EvolutionFrame] = []

        def on_progress(event: PassEvent) -> None:
            self.progress.emit(self.generation_id, event)

        def on_snapshot(spec, world: GeneratedWorld) -> None:
            nonlocal peak_rss
            check_cancelled()
            if spec.name not in milestones:
                return
            if self.config.scale is WorldScale.SMALL:
                pil_img = render_overview(world, max_width=1050, markers=True)
            else:
                pil_img = render_world(world, scale=4, markers=True)
            elapsed_ms = world.pass_results[-1].elapsed_ms if world.pass_results else 0.0
            frames.append(
                EvolutionFrame(
                    pass_index=spec.index,
                    name=spec.name,
                    phase=spec.phase.value,
                    elapsed_ms=elapsed_ms,
                    image=pil_to_qimage(pil_img),
                )
            )
            peak_rss = max(peak_rss, process_rss_mib())

        try:
            world = TerraExplorerPipeline().generate(
                self.config,
                progress=on_progress,
                cancel=self.cancel_event,
                snapshot=on_snapshot,
            )
            check_cancelled()
            overview_pil = render_overview(
                world,
                max_width=1400,
                biome_overlay=self.biome_overlay,
                layer_lines=self.layer_lines,
                markers=self.markers,
            )
            check_cancelled()
            base_scale = 4 if self.config.scale is WorldScale.PREVIEW else 1
            base_pil = render_world(
                world,
                base_scale,
                biome_overlay=self.biome_overlay,
                layer_lines=self.layer_lines,
                markers=self.markers,
            )
            peak_rss = max(peak_rss, process_rss_mib())
            total_seconds = time.perf_counter() - started
            payload = GenerationPayload(
                generation_id=self.generation_id,
                world=world,
                frames=tuple(frames),
                overview_image=pil_to_qimage(overview_pil),
                base_image=pil_to_qimage(base_pil),
                total_seconds=total_seconds,
                peak_rss_mib=peak_rss,
            )
            self.finished.emit(payload)
        except GenerationCancelledError:
            latency_ms = (
                (time.perf_counter() - self._cancel_requested_at) * 1000.0
                if self._cancel_requested_at is not None
                else 0.0
            )
            self.cancelled.emit(self.generation_id, latency_ms)
        except Exception as exc:  # Surface worker exceptions cleanly to the UI thread.
            self.failed.emit(self.generation_id, str(exc))


class GifExportWorker(QtCore.QObject):
    """Exports a generation GIF bound strictly to the displayed world's exact config."""

    finished = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, config: WorldConfig, destination: Path) -> None:
        super().__init__()
        self.config = config
        self.destination = destination

    @QtCore.Slot()
    def run(self) -> None:
        try:
            scale = 4 if self.config.scale is WorldScale.PREVIEW else 1
            save_generation_gif(self.config, self.destination, scale=scale)
            self.finished.emit(str(self.destination))
        except Exception as exc:
            self.failed.emit(str(exc))
