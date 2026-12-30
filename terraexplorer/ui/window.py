"""Main TerraExplorer Desktop Studio window (PySide6 / Qt)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import cast

from PySide6 import QtCore, QtGui, QtWidgets

from terraexplorer.config import WorldConfig, WorldScale
from terraexplorer.model import GeneratedWorld, StructureMarker
from terraexplorer.pipeline import PassEvent
from terraexplorer.render import (
    render_overview,
    render_world,
    save_generation_gif,
    save_npz,
    save_png,
    summary_json,
)
from terraexplorer.ui.minimap import LandmarkJumpBar, PanoramicMinimap
from terraexplorer.ui.panels import GenerationControlsDrawer, PassInspectorDrawer
from terraexplorer.ui.theme import (
    StudioComboBox,
    StudioStyle,
    ThemeMode,
    ThemePalette,
    apply_windows_title_bar,
    build_qpalette,
    build_stylesheet,
    palette_for,
)
from terraexplorer.ui.timeline import EvolutionTimeline
from terraexplorer.ui.viewport import TileProbeResult, ViewMode, WorldDetailView
from terraexplorer.ui.worker import (
    EvolutionFrame,
    GenerationPayload,
    GenerationWorker,
    GifExportWorker,
    pil_to_qpixmap,
    process_rss_mib,
)


class TerraExplorerWindow(QtWidgets.QMainWindow):
    """Dual-viewport panoramic Terraria world-generation studio."""

    generation_finished = QtCore.Signal(object)  # GeneratedWorld
    generation_cancelled = QtCore.Signal(float)  # cancel_latency_ms
    generation_failed = QtCore.Signal(str)
    export_finished = QtCore.Signal(str)
    export_failed = QtCore.Signal(str)

    def __init__(
        self,
        *,
        auto_generate: bool = True,
        initial_scale: WorldScale = WorldScale.SMALL,
        theme: ThemeMode = ThemeMode.DARK,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("TerraExplorer Studio")
        self.resize(1440, 860)
        self.setMinimumSize(1080, 660)
        self._set_window_icon()

        self._theme_mode: ThemeMode = theme
        self._palette: ThemePalette = palette_for(theme)

        self.current_world: GeneratedWorld | None = None
        self.previous_world: GeneratedWorld | None = None
        self._current_base_pixmap: QtGui.QPixmap | None = None
        self._previous_base_pixmap: QtGui.QPixmap | None = None
        self._current_overview_pixmap: QtGui.QPixmap | None = None
        self._previous_overview_pixmap: QtGui.QPixmap | None = None
        self._evolution_frames: tuple[EvolutionFrame, ...] = ()
        self._peak_rss_mib: float = 0.0
        self._last_cancel_latency_ms: float = 0.0
        self._landmark_cycle: dict[str, int] = {}

        self._generation_id: int = 0
        self._worker_thread: QtCore.QThread | None = None
        self._worker: GenerationWorker | None = None
        self._cancel_event: threading.Event | None = None
        self._retiring_threads: list[tuple[QtCore.QThread, QtCore.QObject]] = []

        self._export_thread: QtCore.QThread | None = None
        self._export_worker: GifExportWorker | None = None

        self._build_ui()
        self._build_shortcuts()
        self.controls.set_scale(initial_scale)
        self.apply_theme(theme)

        self._rss_timer = QtCore.QTimer(self)
        self._rss_timer.setInterval(1500)
        self._rss_timer.timeout.connect(self._update_rss_label)
        self._rss_timer.start()
        self._update_rss_label()

        if auto_generate:
            QtCore.QTimer.singleShot(80, self.generate)

    def _set_window_icon(self) -> None:
        assets = Path(__file__).resolve().parents[1] / "assets"
        ico = assets / "terraexplorer.ico"
        png = assets / "terraexplorer_logo.png"
        icon_path = ico if ico.exists() else png
        if icon_path.exists():
            self.setWindowIcon(QtGui.QIcon(str(icon_path)))

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        root_layout = QtWidgets.QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Top Studio Header Bar (44px)
        self.header = self._build_header()
        root_layout.addWidget(self.header)

        # 2. Main 3-column workspace (controls drawer + center dual viewport + inspector)
        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(1)

        self.controls = GenerationControlsDrawer()
        self.controls.config_edited.connect(self._on_controls_edited)
        self.controls.generate_requested.connect(self.generate)
        self.controls.cancel_requested.connect(self.cancel)
        self.controls.export_png_requested.connect(self.export_png_dialog)
        self.controls.export_gif_requested.connect(self.export_gif_dialog)
        self.controls.export_npz_requested.connect(self.export_npz_dialog)
        self.controls.export_json_requested.connect(self.export_json_dialog)

        self.center_panel = self._build_center_workspace()

        self.inspector = PassInspectorDrawer()
        self.inspector.pass_clicked.connect(self._on_pass_clicked)

        self.main_splitter.addWidget(self.controls)
        self.main_splitter.addWidget(self.center_panel)
        self.main_splitter.addWidget(self.inspector)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([256, 904, 280])

        self.toggle_controls_btn.toggled.connect(self._toggle_controls_drawer)
        self.toggle_inspector_btn.toggled.connect(self._toggle_inspector_drawer)

        root_layout.addWidget(self.main_splitter, 1)

        # 3. Bottom slim Status & Telemetry Strip (26px)
        self.status_strip = self._build_status_strip()
        root_layout.addWidget(self.status_strip)

    def _build_header(self) -> QtWidgets.QFrame:
        header = QtWidgets.QFrame()
        header.setObjectName("StudioHeader")
        header.setFixedHeight(44)
        layout = QtWidgets.QHBoxLayout(header)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(10)

        logo_label = QtWidgets.QLabel()
        logo_label.setFixedSize(28, 28)
        logo_path = Path(__file__).resolve().parents[1] / "assets" / "terraexplorer_logo.png"
        if logo_path.exists():
            pix = QtGui.QPixmap(str(logo_path)).scaled(
                28,
                28,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            rounded = QtGui.QPixmap(28, 28)
            rounded.fill(QtCore.Qt.GlobalColor.transparent)
            p = QtGui.QPainter(rounded)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            clip = QtGui.QPainterPath()
            clip.addRoundedRect(0.5, 0.5, 27.0, 27.0, 5.0, 5.0)
            p.setClipPath(clip)
            p.drawPixmap(0, 0, pix)
            p.setClipping(False)
            p.setPen(QtGui.QPen(QtGui.QColor("#2c374b"), 1.0))
            p.drawRoundedRect(0.5, 0.5, 27.0, 27.0, 5.0, 5.0)
            p.end()
            logo_label.setPixmap(rounded)

        title = QtWidgets.QLabel("TerraExplorer")
        title.setObjectName("Wordmark")

        subtitle = QtWidgets.QLabel("World-Generation Studio")
        subtitle.setObjectName("MutedLabel")

        self.world_badge = QtWidgets.QLabel("No world loaded")
        self.world_badge.setObjectName("WorldBadge")

        self.dirty_badge = QtWidgets.QLabel("Unapplied edits")
        self.dirty_badge.setObjectName("DirtyBadge")
        self.dirty_badge.setToolTip(
            "Sidebar settings differ from the displayed world. Click Forge World to regenerate."
        )
        self.dirty_badge.setVisible(False)

        self.toggle_controls_btn = QtWidgets.QToolButton()
        self.toggle_controls_btn.setObjectName("CompactButton")
        self.toggle_controls_btn.setText("Controls")
        self.toggle_controls_btn.setCheckable(True)
        self.toggle_controls_btn.setChecked(True)
        self.toggle_controls_btn.setToolTip("Toggle Generation Controls drawer ([)")

        self.toggle_inspector_btn = QtWidgets.QToolButton()
        self.toggle_inspector_btn.setObjectName("CompactButton")
        self.toggle_inspector_btn.setText("Inspector")
        self.toggle_inspector_btn.setCheckable(True)
        self.toggle_inspector_btn.setChecked(True)
        self.toggle_inspector_btn.setToolTip("Toggle 107-Pass Inspector drawer (])")

        self.theme_button = QtWidgets.QToolButton()
        self.theme_button.setObjectName("CompactButton")
        self.theme_button.setText("Light Theme")
        self.theme_button.setToolTip(
            "Switch between Dark Obsidian and Light Studio themes (Ctrl+T)"
        )
        self.theme_button.clicked.connect(self.toggle_theme)

        layout.addWidget(logo_label)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(4)
        layout.addWidget(self.world_badge)
        layout.addWidget(self.dirty_badge)
        layout.addStretch(1)
        layout.addWidget(self.toggle_controls_btn)
        layout.addWidget(self.toggle_inspector_btn)
        layout.addWidget(self.theme_button)
        return header

    def _build_center_workspace(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.viewport_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.viewport_splitter.setChildrenCollapsible(False)
        self.viewport_splitter.setHandleWidth(2)

        # Top: Full-width panoramic overview minimap
        minimap_frame = QtWidgets.QFrame()
        minimap_frame.setObjectName("MinimapFrame")
        mm_layout = QtWidgets.QVBoxLayout(minimap_frame)
        mm_layout.setContentsMargins(0, 0, 0, 0)
        mm_layout.setSpacing(0)
        self.minimap = PanoramicMinimap()
        self.minimap.camera_center_requested.connect(self._on_minimap_camera_requested)
        self.minimap.landmark_clicked.connect(self._on_minimap_landmark_clicked)
        mm_layout.addWidget(self.minimap)

        # Middle/Main: Landmark jump bar + Detail viewport toolbar + QGraphicsView detail canvas
        detail_container = QtWidgets.QWidget()
        detail_layout = QtWidgets.QVBoxLayout(detail_container)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(0)

        self.landmark_bar = LandmarkJumpBar()
        self.landmark_bar.jump_requested.connect(self.jump_to_landmark)
        detail_layout.addWidget(self.landmark_bar)

        self.detail_view = WorldDetailView()
        self.detail_view.viewport_tiles_changed.connect(self.minimap.set_camera_rect)
        self.detail_view.zoom_changed.connect(self._on_zoom_changed)

        self.viewport_toolbar = self._build_viewport_toolbar()
        detail_layout.addWidget(self.viewport_toolbar)
        detail_layout.addWidget(self.detail_view, 1)

        self.viewport_splitter.addWidget(minimap_frame)
        self.viewport_splitter.addWidget(detail_container)
        self.viewport_splitter.setStretchFactor(0, 0)
        self.viewport_splitter.setStretchFactor(1, 1)
        self.viewport_splitter.setSizes([240, 500])

        layout.addWidget(self.viewport_splitter, 1)

        # Bottom: Docked evolution timeline scrubber
        self.timeline = EvolutionTimeline()
        self.timeline.frame_changed.connect(self._on_timeline_changed)
        layout.addWidget(self.timeline)
        return panel

    def _build_viewport_toolbar(self) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame()
        bar.setObjectName("ViewportToolbar")
        bar.setFixedHeight(34)
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(10, 3, 10, 3)
        layout.setSpacing(6)

        mode_lbl = QtWidgets.QLabel("VIEW")
        mode_lbl.setObjectName("SectionHeading")
        mode_lbl.setStyleSheet("padding-top: 0px;")
        self.compare_combo = StudioComboBox()
        self.compare_combo.setFixedWidth(104)
        self.compare_combo.addItem("Current", "Current")
        self.compare_combo.addItem("Previous", "Previous")
        self.compare_combo.addItem("Split", "Split")
        self.compare_combo.currentIndexChanged.connect(self._on_view_mode_changed)

        self.layers_btn = QtWidgets.QToolButton()
        self.layers_btn.setObjectName("CompactButton")
        self.layers_btn.setText("Layers")
        self.layers_btn.setCheckable(True)
        self.layers_btn.setChecked(True)
        self.layers_btn.setToolTip("Show Surface, Rock, and Underworld depth guide lines")
        self.layers_btn.toggled.connect(self._on_overlay_toggled)

        self.biomes_btn = QtWidgets.QToolButton()
        self.biomes_btn.setObjectName("CompactButton")
        self.biomes_btn.setText("Biomes")
        self.biomes_btn.setCheckable(True)
        self.biomes_btn.setChecked(False)
        self.biomes_btn.setToolTip("Tint solid tiles by biome mask")
        self.biomes_btn.toggled.connect(self._on_overlay_toggled)

        self.markers_btn = QtWidgets.QToolButton()
        self.markers_btn.setObjectName("CompactButton")
        self.markers_btn.setText("Symbols")
        self.markers_btn.setCheckable(True)
        self.markers_btn.setChecked(True)
        self.markers_btn.setToolTip("Show structure markers on overview and map")
        self.markers_btn.toggled.connect(self._on_overlay_toggled)

        self.subtile_btn = QtWidgets.QToolButton()
        self.subtile_btn.setObjectName("CompactButton")
        self.subtile_btn.setText("4× Art")
        self.subtile_btn.setCheckable(True)
        self.subtile_btn.setChecked(True)
        self.subtile_btn.setToolTip(
            "Render procedural 4×4 sub-tile textures when zoomed in on Small worlds"
        )
        self.subtile_btn.toggled.connect(self._on_subtile_toggled)

        self.zoom_readout = QtWidgets.QLabel("1.0×")
        self.zoom_readout.setObjectName("MonoLabel")
        self.zoom_readout.setFixedWidth(44)
        self.zoom_readout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        btn_fit = self._compact_btn("Fit", self.detail_view.fit_scene, "Fit entire map (0)")
        btn_1x = self._compact_btn(
            "1×", lambda: self.detail_view.set_zoom(1.0), "1 pixel per tile (1)"
        )
        btn_2x = self._compact_btn(
            "2×", lambda: self.detail_view.set_zoom(2.0), "2 pixels per tile (2)"
        )
        btn_4x = self._compact_btn(
            "4×", lambda: self.detail_view.set_zoom(4.0), "4 pixels per tile (4)"
        )
        btn_out = self._compact_btn(
            "−", lambda: self.detail_view.zoom_by(1.0 / 1.25), "Zoom out (-)"
        )
        btn_in = self._compact_btn("+", lambda: self.detail_view.zoom_by(1.25), "Zoom in (+)")
        btn_out.setFixedWidth(26)
        btn_in.setFixedWidth(26)

        layout.addWidget(mode_lbl)
        layout.addWidget(self.compare_combo)
        layout.addSpacing(4)
        layout.addWidget(self.layers_btn)
        layout.addWidget(self.biomes_btn)
        layout.addWidget(self.markers_btn)
        layout.addWidget(self.subtile_btn)
        layout.addStretch(1)
        layout.addWidget(self.zoom_readout)
        layout.addWidget(btn_fit)
        layout.addWidget(btn_1x)
        layout.addWidget(btn_2x)
        layout.addWidget(btn_4x)
        layout.addWidget(btn_out)
        layout.addWidget(btn_in)
        return bar

    @staticmethod
    def _compact_btn(label: str, slot, tooltip: str) -> QtWidgets.QPushButton:
        btn = QtWidgets.QPushButton(label)
        btn.setObjectName("CompactButton")
        btn.setToolTip(tooltip)
        btn.clicked.connect(slot)
        return btn

    def _build_status_strip(self) -> QtWidgets.QFrame:
        strip = QtWidgets.QFrame()
        strip.setObjectName("StatusStrip")
        strip.setFixedHeight(26)
        layout = QtWidgets.QHBoxLayout(strip)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(10)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(168)

        self.status_label = QtWidgets.QLabel("Ready. Choose a seed and click Forge World.")
        self.status_label.setObjectName("MutedLabel")

        self.rss_label = QtWidgets.QLabel("RSS -- MiB")
        self.rss_label.setObjectName("MonoMuted")

        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label, 1)
        layout.addWidget(self.rss_label)
        return strip

    def _build_shortcuts(self) -> None:
        bindings = (
            ("Ctrl+G", self.generate),
            ("F5", self.generate),
            ("Escape", self.cancel),
            ("Space", self.timeline.toggle_play),
            ("[", lambda: self.toggle_controls_btn.toggle()),
            ("]", lambda: self.toggle_inspector_btn.toggle()),
            ("Ctrl+T", self.toggle_theme),
            ("0", self.detail_view.fit_scene),
            ("1", lambda: self.detail_view.set_zoom(1.0)),
            ("2", lambda: self.detail_view.set_zoom(2.0)),
            ("4", lambda: self.detail_view.set_zoom(4.0)),
            ("+", lambda: self.detail_view.zoom_by(1.25)),
            ("=", lambda: self.detail_view.zoom_by(1.25)),
            ("-", lambda: self.detail_view.zoom_by(1.0 / 1.25)),
        )
        self._shortcuts: list[QtGui.QShortcut] = []
        for seq, callback in bindings:
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

    def _toggle_controls_drawer(self, visible: bool) -> None:
        self.controls.setVisible(visible)
        QtCore.QTimer.singleShot(0, self._balance_minimap_height)

    def _toggle_inspector_drawer(self, visible: bool) -> None:
        self.inspector.setVisible(visible)
        QtCore.QTimer.singleShot(0, self._balance_minimap_height)

    @property
    def theme_mode(self) -> ThemeMode:
        return self._theme_mode

    def apply_theme(self, mode: ThemeMode) -> None:
        self._theme_mode = mode
        self._palette = palette_for(mode)
        app = QtWidgets.QApplication.instance()
        if isinstance(app, QtWidgets.QApplication):
            app.setStyle(StudioStyle(self._palette))
            app.setPalette(build_qpalette(self._palette))
            app.setStyleSheet(build_stylesheet(self._palette))
        else:
            self.setStyleSheet(build_stylesheet(self._palette))
        self.minimap.set_theme(self._palette)
        self.detail_view.set_theme(self._palette)
        self.inspector.set_theme(self._palette)
        self.theme_button.setText("Light Theme" if mode is ThemeMode.DARK else "Dark Theme")
        apply_windows_title_bar(self, self._palette)

    def toggle_theme(self) -> None:
        next_mode = ThemeMode.LIGHT if self._theme_mode is ThemeMode.DARK else ThemeMode.DARK
        self.apply_theme(next_mode)

    def view_mode(self) -> ViewMode:
        return cast(ViewMode, str(self.compare_combo.currentData()))

    def set_view_mode(self, mode: ViewMode) -> None:
        idx = self.compare_combo.findData(mode)
        if idx >= 0:
            self.compare_combo.setCurrentIndex(idx)

    @property
    def is_generating(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.isRunning()

    def _on_controls_edited(self) -> None:
        if self.current_world is None:
            self.dirty_badge.setVisible(False)
            return
        self.dirty_badge.setVisible(self.controls.build_config() != self.current_world.config)

    def generate(self, config: WorldConfig | None = None) -> None:
        if self.is_generating:
            return
        run_config = config or self.controls.build_config()
        self._generation_id += 1
        gen_id = self._generation_id

        self.timeline.clear("Recording milestones...")
        self.inspector.clear_passes()
        self.progress_bar.setValue(0)
        self.controls.set_running(True)
        self.status_label.setText(
            f"Forging {run_config.scale.value} world '{run_config.seed}' "
            f"({run_config.evil.value})..."
        )

        cancel_event = threading.Event()
        self._cancel_event = cancel_event

        thread = QtCore.QThread(self)
        worker = GenerationWorker(
            gen_id,
            run_config,
            cancel_event,
            biome_overlay=self.biomes_btn.isChecked(),
            layer_lines=self.layers_btn.isChecked(),
            markers=self.markers_btn.isChecked(),
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_worker_progress)
        worker.finished.connect(self._on_worker_finished)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.failed.connect(self._on_worker_failed)

        for sig in (worker.finished, worker.cancelled, worker.failed):
            sig.connect(thread.quit)
        thread.finished.connect(lambda t=thread, w=worker: self._cleanup_worker_thread(t, w))

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def cancel(self) -> None:
        if not self.is_generating or self._worker is None:
            return
        self._worker.mark_cancel_requested()
        self.status_label.setText("Cancelling active pass...")

    def _cleanup_worker_thread(self, thread: QtCore.QThread, worker: QtCore.QObject) -> None:
        if self._worker_thread is thread:
            self._worker_thread = None
            self._worker = None
        self._retiring_threads = [(t, w) for (t, w) in self._retiring_threads if t is not thread]
        worker.deleteLater()
        thread.deleteLater()

    @QtCore.Slot(int, object)
    def _on_worker_progress(self, generation_id: int, event: PassEvent) -> None:
        if generation_id != self._generation_id:
            return
        self.progress_bar.setValue(int(round(event.progress * 100.0)))
        self.status_label.setText(f"{event.spec.index:03d}/{event.total:03d} · {event.spec.name}")
        if event.finished:
            self.inspector.append_pass_event(event)

    @QtCore.Slot(object)
    def _on_worker_finished(self, payload: GenerationPayload) -> None:
        if payload.generation_id != self._generation_id:
            return
        self.previous_world = self.current_world
        self._previous_base_pixmap = self._current_base_pixmap
        self._previous_overview_pixmap = self._current_overview_pixmap

        self.current_world = payload.world
        self._evolution_frames = payload.frames
        self._current_overview_pixmap = QtGui.QPixmap.fromImage(payload.overview_image)
        self._current_base_pixmap = QtGui.QPixmap.fromImage(payload.base_image)
        self._peak_rss_mib = payload.peak_rss_mib
        self._landmark_cycle.clear()

        self.progress_bar.setValue(100)
        self.controls.set_running(False)
        self.controls.set_world_telemetry(payload.world, payload.peak_rss_mib)
        self.inspector.set_pass_results(payload.world.pass_results)
        self.timeline.set_frames(payload.frames)
        self.landmark_bar.update_available(payload.world.structures, has_world=True)
        self._update_world_badge()
        self._on_controls_edited()

        self._balance_minimap_height()
        self._refresh_views(preserve_camera=False)
        self._frame_initial_view()
        self._update_rss_label()

        gen_s = float(payload.world.metadata.get("generation_seconds", payload.total_seconds))
        self.status_label.setText(
            f"World sealed in {gen_s:.2f}s (render {payload.total_seconds:.2f}s) · "
            f"{len(payload.world.structures)} landmarks"
        )
        self.generation_finished.emit(payload.world)

    @QtCore.Slot(int, float)
    def _on_worker_cancelled(self, generation_id: int, cancel_latency_ms: float) -> None:
        if generation_id != self._generation_id:
            return
        self._last_cancel_latency_ms = cancel_latency_ms
        self.controls.set_running(False)
        self.progress_bar.setValue(0)
        if self._evolution_frames:
            self.timeline.set_frames(self._evolution_frames)
        else:
            self.timeline.clear("Generation cancelled")
        self.status_label.setText(f"Generation cancelled ({cancel_latency_ms:.1f} ms stop latency)")
        self.generation_cancelled.emit(cancel_latency_ms)

    @QtCore.Slot(int, str)
    def _on_worker_failed(self, generation_id: int, message: str) -> None:
        if generation_id != self._generation_id:
            return
        self.controls.set_running(False)
        self.status_label.setText(f"Generation failed: {message}")
        self.generation_failed.emit(message)
        if self.isVisible():
            QtWidgets.QMessageBox.critical(self, "TerraExplorer Generation Error", message)

    def _update_world_badge(self) -> None:
        if self.current_world is None:
            self.world_badge.setText("No world loaded")
            return
        cfg = self.current_world.config
        hm = " · Hardmode" if cfg.hardmode else ""
        self.world_badge.setText(
            f"{cfg.seed} · {self.current_world.shape[1]}×{self.current_world.shape[0]} · "
            f"{cfg.evil.value.title()}{hm}"
        )

    def _balance_minimap_height(self) -> None:
        """Size the panoramic minimap proportionally to eliminate dead void space."""

        if self.current_world is None:
            return
        center_w = max(480, self.center_panel.width())
        center_h = max(360, self.center_panel.height() - self.timeline.height())
        if self.current_world.config.scale is WorldScale.SMALL:
            ideal_h = int(round(center_w / 3.5))
            mm_h = max(145, min(int(center_h * 0.36), ideal_h))
        else:
            mm_h = max(125, min(175, int(center_h * 0.28)))
        self.viewport_splitter.setSizes([mm_h, max(200, center_h - mm_h)])

    def _frame_initial_view(self) -> None:
        """Center detail view at crisp zoom on Spawn so zero dead void appears."""

        world = self.current_world
        if world is None:
            return
        if self.view_mode() == "Split" and self.previous_world is not None:
            self.detail_view.fit_scene()
            return
        if world.config.scale is WorldScale.SMALL:
            spawn = next((m for m in world.structures if m.kind == "Spawn"), None)
            if spawn is not None:
                cx = spawn.x + spawn.width * 0.5
                cy = min(float(world.shape[0] - 120), spawn.y + 42.0)
            else:
                cx = world.shape[1] * 0.5
                cy = float(world.layers.world_surface + 32)
            self.detail_view.focus_on_tile(cx, cy, zoom=2.5)
        else:
            self.detail_view.fit_scene()

    def _refresh_views(self, *, preserve_camera: bool = True) -> None:
        mode = self.view_mode()
        self.detail_view.set_render_options(
            biome_overlay=self.biomes_btn.isChecked(),
            layer_lines=self.layers_btn.isChecked(),
            markers=self.markers_btn.isChecked(),
            subtile_detail=self.subtile_btn.isChecked(),
        )

        # Minimap always mirrors the inspected world (Current or Previous)
        mm_world = (
            self.previous_world
            if (mode == "Previous" and self.previous_world is not None)
            else self.current_world
        )
        mm_pix = (
            self._previous_overview_pixmap
            if (mode == "Previous" and self._previous_overview_pixmap is not None)
            else self._current_overview_pixmap
        )

        showing_history = (
            mode == "Current" and bool(self._evolution_frames) and not self.timeline.is_at_final
        )
        if showing_history:
            frame = self._evolution_frames[self.timeline.current_index]
            frame_pix = QtGui.QPixmap.fromImage(frame.image)
            self.minimap.set_world_overview(
                mm_world, frame_pix, show_pins=self.markers_btn.isChecked()
            )
            self.detail_view.display_world_scene(
                mode,
                self.current_world,
                self.previous_world,
                current_pixmap=frame_pix,
                previous_pixmap=self._previous_base_pixmap,
                showing_history=True,
                preserve_camera=preserve_camera,
            )
            return

        self.minimap.set_world_overview(mm_world, mm_pix, show_pins=self.markers_btn.isChecked())
        self.detail_view.display_world_scene(
            mode,
            self.current_world,
            self.previous_world,
            current_pixmap=self._current_base_pixmap,
            previous_pixmap=self._previous_base_pixmap,
            showing_history=False,
            preserve_camera=preserve_camera,
        )

    def _rerender_cached_pixmaps(self) -> None:
        bio = self.biomes_btn.isChecked()
        lay = self.layers_btn.isChecked()
        mrk = self.markers_btn.isChecked()
        if self.current_world is not None:
            self._current_overview_pixmap = pil_to_qpixmap(
                render_overview(
                    self.current_world,
                    max_width=1400,
                    biome_overlay=bio,
                    layer_lines=lay,
                    markers=mrk,
                )
            )
            c_scale = 4 if self.current_world.config.scale is WorldScale.PREVIEW else 1
            self._current_base_pixmap = pil_to_qpixmap(
                render_world(
                    self.current_world,
                    c_scale,
                    biome_overlay=bio,
                    layer_lines=lay,
                    markers=mrk,
                )
            )
        if self.previous_world is not None:
            self._previous_overview_pixmap = pil_to_qpixmap(
                render_overview(
                    self.previous_world,
                    max_width=1400,
                    biome_overlay=bio,
                    layer_lines=lay,
                    markers=mrk,
                )
            )
            p_scale = 4 if self.previous_world.config.scale is WorldScale.PREVIEW else 1
            self._previous_base_pixmap = pil_to_qpixmap(
                render_world(
                    self.previous_world,
                    p_scale,
                    biome_overlay=bio,
                    layer_lines=lay,
                    markers=mrk,
                )
            )

    def _on_overlay_toggled(self) -> None:
        if self.current_world is None:
            return
        self._rerender_cached_pixmaps()
        self._refresh_views(preserve_camera=True)

    def _on_subtile_toggled(self) -> None:
        self.detail_view.set_render_options(
            biome_overlay=self.biomes_btn.isChecked(),
            layer_lines=self.layers_btn.isChecked(),
            markers=self.markers_btn.isChecked(),
            subtile_detail=self.subtile_btn.isChecked(),
        )
        self.detail_view.refresh_subtile_detail_now()

    def _on_view_mode_changed(self) -> None:
        self.timeline.stop()
        mode = self.view_mode()
        self._refresh_views(preserve_camera=(mode != "Split"))
        if mode == "Split":
            self.detail_view.fit_scene()

    def _on_timeline_changed(self, _index: int) -> None:
        if self.view_mode() == "Current" and self.current_world is not None:
            self._refresh_views(preserve_camera=True)

    def _on_pass_clicked(self, pass_name: str) -> None:
        if self.timeline.jump_to_pass_name(pass_name):
            if self.view_mode() != "Current":
                self.set_view_mode("Current")
            self.status_label.setText(f"Jumped evolution rail to '{pass_name}'")

    def _on_minimap_camera_requested(self, tx: float, ty: float) -> None:
        self.detail_view.center_on_tile(tx, ty)

    def _on_minimap_landmark_clicked(self, marker: StructureMarker) -> None:
        cx = marker.x + marker.width * 0.5
        cy = marker.y + marker.height * 0.5
        is_small = self.current_world and self.current_world.config.scale is WorldScale.SMALL
        zoom = 2.5 if is_small else 8.0
        self.detail_view.focus_on_tile(cx, cy, zoom=zoom)
        self.status_label.setText(f"Focused on {marker.kind} at ({int(cx)}, {int(cy)})")

    def jump_to_landmark(self, kind: str) -> bool:
        """Center and zoom the detail viewport onto the requested landmark category."""

        world = self.current_world
        if world is None:
            return False
        if self.view_mode() != "Current":
            self.set_view_mode("Current")
        if not self.timeline.is_at_final:
            self.timeline.jump_to_final()

        zoom = 2.5 if world.config.scale is WorldScale.SMALL else 8.0
        if kind == "__underworld__":
            cx = world.shape[1] * 0.5
            cy = min(
                float(world.shape[0] - 8),
                float(world.layers.underworld)
                + (85.0 if world.config.scale is WorldScale.SMALL else 10.0),
            )
            self.detail_view.focus_on_tile(cx, cy, zoom=zoom)
            self.status_label.setText(f"Focused on Underworld ({int(cx)}, {int(cy)})")
            return True

        matches = [m for m in world.structures if m.kind == kind]
        if not matches:
            return False
        idx = self._landmark_cycle.get(kind, 0) % len(matches)
        self._landmark_cycle[kind] = idx + 1
        marker = matches[idx]
        cx = marker.x + marker.width * 0.5
        cy = marker.y + marker.height * 0.5
        self.detail_view.focus_on_tile(cx, cy, zoom=zoom)
        suffix = f" ({idx + 1}/{len(matches)})" if len(matches) > 1 else ""
        self.status_label.setText(f"Focused on {marker.kind}{suffix} at ({int(cx)}, {int(cy)})")
        return True

    def _on_zoom_changed(self, factor: float) -> None:
        self.zoom_readout.setText(f"{factor:.1f}×")

    def _update_rss_label(self) -> None:
        rss = process_rss_mib()
        if rss > 0:
            self._peak_rss_mib = max(self._peak_rss_mib, rss)
            self.rss_label.setText(f"RSS {rss:.0f} MiB")

    def probe_scene_point(self, sx: float, sy: float) -> TileProbeResult:
        """Expose scene-coordinate probing cleanly for inspection & automated tests."""

        return self.detail_view.probe_at_scene(sx, sy)

    # --- Strict Displayed-World Exports (closes P1.2) ---

    def export_png_to(self, destination: str | Path) -> Path:
        if self.current_world is None:
            raise RuntimeError("No generated world is available to export.")
        world = self.current_world
        scale = 4 if world.config.scale is WorldScale.PREVIEW else 1
        saved = save_png(
            world,
            destination,
            scale=scale,
            biome_overlay=self.biomes_btn.isChecked(),
            layer_lines=self.layers_btn.isChecked(),
            markers=self.markers_btn.isChecked(),
        )
        self.status_label.setText(f"Exported PNG ({world.config.seed}) -> {saved.name}")
        self.export_finished.emit(str(saved))
        return saved

    def export_npz_to(self, destination: str | Path) -> Path:
        if self.current_world is None:
            raise RuntimeError("No generated world is available to export.")
        world = self.current_world
        saved = save_npz(world, destination)
        self.status_label.setText(f"Exported NumPy archive ({world.config.seed}) -> {saved.name}")
        self.export_finished.emit(str(saved))
        return saved

    def export_json_to(self, destination: str | Path) -> Path:
        if self.current_world is None:
            raise RuntimeError("No generated world is available to export.")
        world = self.current_world
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(summary_json(world), encoding="utf-8")
        self.status_label.setText(f"Exported summary JSON ({world.config.seed}) -> {dest.name}")
        self.export_finished.emit(str(dest))
        return dest

    def export_gif_to(self, destination: str | Path, *, synchronous: bool = False) -> Path | None:
        """Export a generation GIF strictly from ``current_world.config``."""

        if self.current_world is None:
            raise RuntimeError("No generated world is available to export.")
        bound_config = self.current_world.config
        dest = Path(destination)
        if synchronous:
            scale = 4 if bound_config.scale is WorldScale.PREVIEW else 1
            saved = save_generation_gif(bound_config, dest, scale=scale)
            self.status_label.setText(f"Exported GIF ({bound_config.seed}) -> {saved.name}")
            self.export_finished.emit(str(saved))
            return saved

        if self._export_thread is not None and self._export_thread.isRunning():
            return None
        self.status_label.setText(
            f"Rendering {bound_config.scale.value} GIF for '{bound_config.seed}'..."
        )
        thread = QtCore.QThread(self)
        worker = GifExportWorker(bound_config, dest)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_gif_export_finished)
        worker.failed.connect(self._on_gif_export_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(lambda t=thread, w=worker: self._cleanup_export_thread(t, w))
        self._export_thread = thread
        self._export_worker = worker
        thread.start()
        return None

    def _cleanup_export_thread(self, thread: QtCore.QThread, worker: QtCore.QObject) -> None:
        if self._export_thread is thread:
            self._export_thread = None
            self._export_worker = None
        worker.deleteLater()
        thread.deleteLater()

    @QtCore.Slot(str)
    def _on_gif_export_finished(self, path_str: str) -> None:
        self.status_label.setText(f"Exported GIF -> {Path(path_str).name}")
        self.export_finished.emit(path_str)

    @QtCore.Slot(str)
    def _on_gif_export_failed(self, message: str) -> None:
        self.status_label.setText(f"GIF export failed: {message}")
        self.export_failed.emit(message)
        if self.isVisible():
            QtWidgets.QMessageBox.critical(self, "TerraExplorer Export Error", message)

    def _safe_export_dialog(
        self, title: str, file_filter: str, default_name: str, exporter
    ) -> None:
        if self.current_world is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, default_name, file_filter)
        if not path:
            return
        try:
            exporter(Path(path))
        except Exception as exc:
            self.status_label.setText(f"Export failed: {exc}")
            self.export_failed.emit(str(exc))
            if self.isVisible():
                QtWidgets.QMessageBox.critical(self, "TerraExplorer Export Error", str(exc))

    def export_png_dialog(self) -> None:
        self._safe_export_dialog(
            "Export World Map PNG",
            "PNG Image (*.png)",
            "terraexplorer_world.png",
            self.export_png_to,
        )

    def export_gif_dialog(self) -> None:
        self._safe_export_dialog(
            "Export Generation Milestone GIF",
            "GIF Animation (*.gif)",
            "terraexplorer_generation.gif",
            lambda p: self.export_gif_to(p, synchronous=False),
        )

    def export_npz_dialog(self) -> None:
        self._safe_export_dialog(
            "Export Analysis NumPy Archive",
            "NumPy Compressed Archive (*.npz)",
            "terraexplorer_world.npz",
            self.export_npz_to,
        )

    def export_json_dialog(self) -> None:
        self._safe_export_dialog(
            "Export World Telemetry JSON",
            "JSON Document (*.json)",
            "terraexplorer_world.json",
            self.export_json_to,
        )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.current_world is not None:
            self._balance_minimap_height()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.timeline.stop()
        self._rss_timer.stop()
        if self._worker is not None:
            self._worker.mark_cancel_requested()
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(4000)
        if self._export_thread is not None and self._export_thread.isRunning():
            self._export_thread.quit()
            self._export_thread.wait(4000)
        super().closeEvent(event)
