"""Collapsible left Generation Controls drawer and right 107-Pass Inspector drawer."""

from __future__ import annotations

import secrets

from PySide6 import QtCore, QtGui, QtWidgets

from terraexplorer.config import Difficulty, Evil, WorldConfig, WorldScale
from terraexplorer.model import GeneratedWorld, PassResult
from terraexplorer.passes import Phase
from terraexplorer.pipeline import PassEvent
from terraexplorer.ui.theme import DARK_PALETTE, StudioComboBox, ThemePalette, mono_font


class GenerationControlsDrawer(QtWidgets.QFrame):
    """Left collapsible drawer for seed, world options, phases, actions, exports, and telemetry."""

    config_edited = QtCore.Signal()
    generate_requested = QtCore.Signal()
    cancel_requested = QtCore.Signal()
    export_png_requested = QtCore.Signal()
    export_gif_requested = QtCore.Signal()
    export_npz_requested = QtCore.Signal()
    export_json_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SideDrawer")
        self.setMinimumWidth(244)
        self.setMaximumWidth(300)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(11, 8, 11, 10)
        layout.setSpacing(6)
        scroll.setWidget(body)

        # 1. Seed section
        layout.addWidget(self._section_label("WORLD SEED"))
        seed_row = QtWidgets.QHBoxLayout()
        seed_row.setSpacing(6)
        self.seed_edit = QtWidgets.QLineEdit("TerraExplorer")
        self.seed_edit.setPlaceholderText("Enter world seed...")
        self.seed_edit.textChanged.connect(self._emit_edited)
        self.seed_edit.returnPressed.connect(self.generate_requested.emit)

        self.roll_button = QtWidgets.QPushButton("Roll")
        self.roll_button.setObjectName("CompactButton")
        self.roll_button.setFixedWidth(48)
        self.roll_button.setToolTip("Generate a random seed")
        self.roll_button.clicked.connect(self.randomize_seed)

        seed_row.addWidget(self.seed_edit, 1)
        seed_row.addWidget(self.roll_button)
        layout.addLayout(seed_row)

        # 2. World configuration
        layout.addWidget(self._section_label("CONFIGURATION"))
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        scale_lbl = QtWidgets.QLabel("Scale")
        scale_lbl.setObjectName("MutedLabel")
        self.scale_combo = StudioComboBox()
        self.scale_combo.addItem("Small (4200×1200)", WorldScale.SMALL.value)
        self.scale_combo.addItem("Preview (240×140)", WorldScale.PREVIEW.value)
        self.scale_combo.currentIndexChanged.connect(self._emit_edited)

        evil_lbl = QtWidgets.QLabel("Evil")
        evil_lbl.setObjectName("MutedLabel")
        self.evil_combo = StudioComboBox()
        self.evil_combo.addItem("Corruption", Evil.CORRUPTION.value)
        self.evil_combo.addItem("Crimson", Evil.CRIMSON.value)
        self.evil_combo.currentIndexChanged.connect(self._emit_edited)

        diff_lbl = QtWidgets.QLabel("Difficulty")
        diff_lbl.setObjectName("MutedLabel")
        diff_lbl.setToolTip(
            "Metadata-only difficulty label; active generation passes do not branch on it yet."
        )
        self.difficulty_combo = StudioComboBox()
        self.difficulty_combo.setToolTip(
            "Metadata-only label stored in exports; Classic, Expert, and Master "
            "generate identical terrain."
        )
        self.difficulty_combo.addItem("Classic (meta)", Difficulty.CLASSIC.value)
        self.difficulty_combo.addItem("Expert (meta)", Difficulty.EXPERT.value)
        self.difficulty_combo.addItem("Master (meta)", Difficulty.MASTER.value)
        self.difficulty_combo.currentIndexChanged.connect(self._emit_edited)

        form.addWidget(scale_lbl, 0, 0)
        form.addWidget(self.scale_combo, 0, 1)
        form.addWidget(evil_lbl, 1, 0)
        form.addWidget(self.evil_combo, 1, 1)
        form.addWidget(diff_lbl, 2, 0)
        form.addWidget(self.difficulty_combo, 2, 1)
        form.setColumnStretch(1, 1)
        layout.addLayout(form)

        self.hardmode_check = QtWidgets.QCheckBox("Apply Hardmode V")
        self.hardmode_check.toggled.connect(self._emit_edited)
        layout.addWidget(self.hardmode_check)

        # 3. Generation Phases
        layout.addWidget(self._section_label("GENERATION PHASES"))
        self.phase_checks: dict[str, QtWidgets.QCheckBox] = {}
        phase_box = QtWidgets.QVBoxLayout()
        phase_box.setSpacing(2)
        for phase in Phase:
            cb = QtWidgets.QCheckBox(phase.value)
            cb.setChecked(True)
            if phase is Phase.TERRAIN:
                cb.setEnabled(False)
                cb.setToolTip("Terrain baseline is always required.")
            cb.toggled.connect(self._emit_edited)
            self.phase_checks[phase.value] = cb
            phase_box.addWidget(cb)
        layout.addLayout(phase_box)

        # 4. Primary Forge / Cancel Actions
        action_row = QtWidgets.QHBoxLayout()
        action_row.setSpacing(6)
        self.generate_button = QtWidgets.QPushButton("Forge World")
        self.generate_button.setObjectName("PrimaryButton")
        self.generate_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.generate_button.setToolTip("Generate world from current settings (Ctrl+G / F5)")
        self.generate_button.clicked.connect(self.generate_requested.emit)

        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setObjectName("DangerButton")
        self.cancel_button.setFixedWidth(72)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setToolTip("Cancel running generation cooperatively (Esc)")
        self.cancel_button.clicked.connect(self.cancel_requested.emit)

        action_row.addWidget(self.generate_button, 1)
        action_row.addWidget(self.cancel_button)
        layout.addLayout(action_row)

        # 5. Export Active World (strictly bound to displayed world)
        layout.addWidget(self._section_label("EXPORT DISPLAYED WORLD"))
        self.export_bound_label = QtWidgets.QLabel("No world generated yet")
        self.export_bound_label.setObjectName("MonoMuted")
        self.export_bound_label.setToolTip(
            "Exports always save the currently displayed world and its exact config."
        )
        layout.addWidget(self.export_bound_label)

        export_grid = QtWidgets.QGridLayout()
        export_grid.setSpacing(6)
        self.export_png_btn = QtWidgets.QPushButton("PNG Map")
        self.export_gif_btn = QtWidgets.QPushButton("Milestone GIF")
        self.export_npz_btn = QtWidgets.QPushButton("NumPy .npz")
        self.export_json_btn = QtWidgets.QPushButton("Summary .json")
        for btn in (
            self.export_png_btn,
            self.export_gif_btn,
            self.export_npz_btn,
            self.export_json_btn,
        ):
            btn.setObjectName("CompactButton")
            btn.setEnabled(False)
        self.export_png_btn.clicked.connect(self.export_png_requested.emit)
        self.export_gif_btn.clicked.connect(self.export_gif_requested.emit)
        self.export_npz_btn.clicked.connect(self.export_npz_requested.emit)
        self.export_json_btn.clicked.connect(self.export_json_requested.emit)

        export_grid.addWidget(self.export_png_btn, 0, 0)
        export_grid.addWidget(self.export_gif_btn, 0, 1)
        export_grid.addWidget(self.export_npz_btn, 1, 0)
        export_grid.addWidget(self.export_json_btn, 1, 1)
        layout.addLayout(export_grid)

        # 6. Telemetry Card
        layout.addWidget(self._section_label("WORLD TELEMETRY"))
        card = QtWidgets.QFrame()
        card.setObjectName("TelemetryCard")
        card_grid = QtWidgets.QGridLayout(card)
        card_grid.setContentsMargins(9, 8, 9, 8)
        card_grid.setHorizontalSpacing(8)
        card_grid.setVerticalSpacing(3)

        self._metric_values: dict[str, QtWidgets.QLabel] = {}
        rows = (
            ("seed_id", "Seed ID"),
            ("dimensions", "Dimensions"),
            ("gen_time", "Gen time"),
            ("world_mem", "Grid RAM"),
            ("rss_mem", "Peak RSS"),
            ("air_pct", "Open air"),
            ("landmarks", "Landmarks"),
            ("underworld", "Underworld"),
        )
        for row_idx, (key, title) in enumerate(rows):
            key_lbl = QtWidgets.QLabel(title)
            key_lbl.setObjectName("MutedLabel")
            val_lbl = QtWidgets.QLabel("--")
            val_lbl.setObjectName("MonoLabel")
            val_lbl.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
            card_grid.addWidget(key_lbl, row_idx, 0)
            card_grid.addWidget(val_lbl, row_idx, 1)
            self._metric_values[key] = val_lbl
        card_grid.setColumnStretch(1, 1)
        layout.addWidget(card)
        layout.addStretch(1)

    @staticmethod
    def _section_label(text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setObjectName("SectionHeading")
        return label

    def _emit_edited(self, *_args: object) -> None:
        self.config_edited.emit()

    def randomize_seed(self) -> None:
        self.seed_edit.setText(f"forge-{secrets.token_hex(4)}")

    def build_config(self) -> WorldConfig:
        enabled = tuple(name for name, cb in self.phase_checks.items() if cb.isChecked())
        enabled_phases = None if len(enabled) == len(self.phase_checks) else enabled
        return WorldConfig(
            seed=self.seed_edit.text().strip() or "TerraExplorer",
            scale=WorldScale(str(self.scale_combo.currentData())),
            evil=Evil(str(self.evil_combo.currentData())),
            difficulty=Difficulty(str(self.difficulty_combo.currentData())),
            hardmode=self.hardmode_check.isChecked(),
            enabled_phases=enabled_phases,
        )

    def set_scale(self, scale: WorldScale) -> None:
        idx = self.scale_combo.findData(scale.value)
        if idx >= 0:
            self.scale_combo.setCurrentIndex(idx)

    def set_running(self, running: bool) -> None:
        self.generate_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)

    def set_world_telemetry(self, world: GeneratedWorld | None, peak_rss_mib: float = 0.0) -> None:
        has_world = world is not None
        for btn in (
            self.export_png_btn,
            self.export_gif_btn,
            self.export_npz_btn,
            self.export_json_btn,
        ):
            btn.setEnabled(has_world)
        if world is None:
            self.export_bound_label.setText("No world generated yet")
            for lbl in self._metric_values.values():
                lbl.setText("--")
            return

        seed_text = str(world.config.seed)
        if len(seed_text) > 16:
            seed_text = f"{seed_text[:15]}…"
        self.export_bound_label.setText(f"Bound: {seed_text} · {world.config.scale.value}")
        self._metric_values["seed_id"].setText(str(world.metadata.get("seed_value", "--")))
        self._metric_values["dimensions"].setText(f"{world.shape[1]}×{world.shape[0]}")
        gen_s = float(world.metadata.get("generation_seconds", 0.0))
        self._metric_values["gen_time"].setText(f"{gen_s:.2f} s")
        self._metric_values["world_mem"].setText(f"{world.memory_bytes / 1048576.0:.1f} MiB")
        self._metric_values["rss_mem"].setText(
            f"{peak_rss_mib:.0f} MiB" if peak_rss_mib > 0 else "--"
        )
        air_pct = float(world.metadata.get("air_fraction", 0.0)) * 100.0
        self._metric_values["air_pct"].setText(f"{air_pct:.1f}%")
        self._metric_values["landmarks"].setText(str(len(world.structures)))
        self._metric_values["underworld"].setText(f"y={world.layers.underworld}")


class PassInspectorDrawer(QtWidgets.QFrame):
    """Right collapsible drawer showing searchable 107-pass timings & fidelity breakdown."""

    pass_clicked = QtCore.Signal(str)  # pass name

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorDrawer")
        self.setMinimumWidth(250)
        self.setMaximumWidth(360)
        self._palette: ThemePalette = DARK_PALETTE
        self._active_filter: str = "all"
        self._rows: list[PassResult] = []

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 8)
        layout.setSpacing(6)

        header_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("107-PASS INSPECTOR")
        title.setObjectName("SectionHeading")
        title.setStyleSheet("padding-top: 0px;")
        self.count_label = QtWidgets.QLabel("0 passes")
        self.count_label.setObjectName("MonoMuted")
        header_row.addWidget(title)
        header_row.addStretch(1)
        header_row.addWidget(self.count_label)
        layout.addLayout(header_row)

        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Filter passes by name or phase...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search_edit)

        pill_row = QtWidgets.QHBoxLayout()
        pill_row.setSpacing(4)
        self._filter_buttons: dict[str, QtWidgets.QPushButton] = {}
        for key, label in (
            ("all", "All"),
            ("modeled", "Modeled"),
            ("approximated", "Approx"),
            ("documented", "Doc"),
        ):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("FilterPill")
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.clicked.connect(lambda _c=False, k=key: self._set_filter(k))
            self._filter_buttons[key] = btn
            pill_row.addWidget(btn)
        pill_row.addStretch(1)
        layout.addLayout(pill_row)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["#", "Pass", "ms"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(23)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 42)
        self.table.setColumnWidth(2, 56)
        self.table.cellClicked.connect(self._on_row_clicked)
        layout.addWidget(self.table, 1)

        self.summary_label = QtWidgets.QLabel("Awaiting generation")
        self.summary_label.setObjectName("MonoMuted")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

    def set_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self._recolor_rows()

    def clear_passes(self) -> None:
        self._rows.clear()
        self.table.setRowCount(0)
        self.count_label.setText("0 passes")
        self.summary_label.setText("Running pipeline...")

    def append_pass_event(self, event: PassEvent) -> None:
        if not event.finished:
            return
        result = PassResult(
            index=event.spec.index,
            name=event.spec.name,
            phase=event.spec.phase.value,
            fidelity=event.spec.fidelity.value,
            elapsed_ms=event.elapsed_ms,
        )
        self._rows.append(result)
        row_idx = self.table.rowCount()
        self.table.insertRow(row_idx)
        self._populate_row(row_idx, result)
        visible = self._matches_filter(result)
        self.table.setRowHidden(row_idx, not visible)
        self.count_label.setText(f"{len(self._rows)}/{event.total}")
        if visible:
            self.table.scrollToBottom()

    def set_pass_results(self, results: list[PassResult]) -> None:
        self._rows = list(results)
        self.table.setRowCount(len(self._rows))
        for idx, result in enumerate(self._rows):
            self._populate_row(idx, result)
        self._apply_filter()
        modeled = sum(r.fidelity == "modeled" for r in results)
        approx = sum(r.fidelity == "approximated" for r in results)
        doc = sum(r.fidelity == "documented" for r in results)
        slowest = max(results, key=lambda r: r.elapsed_ms, default=None)
        slow_str = f" · Peak: {slowest.name} ({slowest.elapsed_ms:.0f}ms)" if slowest else ""
        self.count_label.setText(f"{len(results)} passes")
        self.summary_label.setText(f"Mod {modeled} · Aprx {approx} · Doc {doc}{slow_str}")

    def _fidelity_color(self, fidelity: str) -> QtGui.QColor:
        if fidelity == "modeled":
            return QtGui.QColor(self._palette.badge_modeled)
        if fidelity == "approximated":
            return QtGui.QColor(self._palette.badge_approx)
        return QtGui.QColor(self._palette.badge_doc)

    def _populate_row(self, row_idx: int, result: PassResult) -> None:
        mono = mono_font(9)

        idx_item = QtWidgets.QTableWidgetItem(f"{result.index:03d}")
        idx_item.setFont(mono)
        idx_item.setTextAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        idx_item.setForeground(QtGui.QColor(self._palette.text_muted))

        name_item = QtWidgets.QTableWidgetItem(f"● {result.name}")
        name_item.setData(QtCore.Qt.ItemDataRole.UserRole, result.name)
        name_item.setForeground(self._fidelity_color(result.fidelity))
        tip = f"#{result.index} {result.name}\nPhase: {result.phase}\nFidelity: {result.fidelity}"
        if result.note:
            tip += f"\nNote: {result.note}"
        name_item.setToolTip(tip)

        time_item = QtWidgets.QTableWidgetItem(f"{result.elapsed_ms:.1f}")
        time_item.setFont(mono)
        time_item.setTextAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        self.table.setItem(row_idx, 0, idx_item)
        self.table.setItem(row_idx, 1, name_item)
        self.table.setItem(row_idx, 2, time_item)

    def _recolor_rows(self) -> None:
        for idx, result in enumerate(self._rows):
            if idx >= self.table.rowCount():
                break
            idx_item = self.table.item(idx, 0)
            name_item = self.table.item(idx, 1)
            if idx_item is not None:
                idx_item.setForeground(QtGui.QColor(self._palette.text_muted))
            if name_item is not None:
                name_item.setForeground(self._fidelity_color(result.fidelity))

    def _set_filter(self, key: str) -> None:
        self._active_filter = key
        for name, btn in self._filter_buttons.items():
            btn.setChecked(name == key)
        self._apply_filter()

    def _matches_filter(self, result: PassResult) -> bool:
        if self._active_filter != "all" and result.fidelity != self._active_filter:
            return False
        query = self.search_edit.text().strip().lower()
        if not query:
            return True
        return query in result.name.lower() or query in result.phase.lower()

    def _apply_filter(self) -> None:
        visible_count = 0
        for idx, result in enumerate(self._rows):
            show = self._matches_filter(result)
            self.table.setRowHidden(idx, not show)
            if show:
                visible_count += 1
        if self._rows:
            self.count_label.setText(f"{visible_count}/{len(self._rows)}")

    def _on_row_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 1)
        if item is not None:
            name = item.data(QtCore.Qt.ItemDataRole.UserRole)
            if isinstance(name, str):
                self.pass_clicked.emit(name)
