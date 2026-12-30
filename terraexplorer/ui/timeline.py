"""Docked evolution timeline scrubber with reversible milestone playback."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from terraexplorer.ui.worker import EvolutionFrame


class EvolutionTimeline(QtWidgets.QFrame):
    """Compact bottom scrubber bar for the 25/26 pipeline milestones."""

    frame_changed = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TimelineBar")
        self.setFixedHeight(44)

        self._frames: tuple[EvolutionFrame, ...] = ()
        self._playing = False
        self._direction = 1
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._advance)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 12, 4)
        layout.setSpacing(6)

        self.prev_button = QtWidgets.QPushButton("<")
        self.prev_button.setObjectName("CompactButton")
        self.prev_button.setFixedWidth(28)
        self.prev_button.setToolTip("Previous milestone")
        self.prev_button.clicked.connect(lambda: self.step(-1))

        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.setObjectName("CompactButton")
        self.play_button.setFixedWidth(56)
        self.play_button.setToolTip("Play / Pause evolution bounce (Space)")
        self.play_button.clicked.connect(self.toggle_play)

        self.next_button = QtWidgets.QPushButton(">")
        self.next_button.setObjectName("CompactButton")
        self.next_button.setFixedWidth(28)
        self.next_button.setToolTip("Next milestone")
        self.next_button.clicked.connect(lambda: self.step(1))

        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(1)
        self.slider.valueChanged.connect(self._on_slider_changed)

        self.counter_label = QtWidgets.QLabel("00/00")
        self.counter_label.setObjectName("MonoMuted")
        self.counter_label.setFixedWidth(44)
        self.counter_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        self.pass_label = QtWidgets.QLabel("Awaiting world")
        self.pass_label.setMinimumWidth(145)
        self.pass_label.setMaximumWidth(220)

        self.phase_label = QtWidgets.QLabel("")
        self.phase_label.setObjectName("MutedLabel")

        self.timing_label = QtWidgets.QLabel("")
        self.timing_label.setObjectName("MonoMuted")
        self.timing_label.setFixedWidth(68)
        self.timing_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        layout.addWidget(self.prev_button)
        layout.addWidget(self.play_button)
        layout.addWidget(self.next_button)
        layout.addSpacing(4)
        layout.addWidget(self.slider, 1)
        layout.addSpacing(6)
        layout.addWidget(self.counter_label)
        layout.addWidget(self.pass_label)
        layout.addWidget(self.phase_label)
        layout.addWidget(self.timing_label)

        self._set_controls_enabled(False)

    @property
    def frames(self) -> tuple[EvolutionFrame, ...]:
        return self._frames

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def current_index(self) -> int:
        return self.slider.value()

    @property
    def is_at_final(self) -> bool:
        return not self._frames or self.slider.value() >= len(self._frames) - 1

    def clear(self, message: str = "Recording milestones...") -> None:
        self.stop()
        self._frames = ()
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.counter_label.setText("--/--")
        self.pass_label.setText(message)
        self.phase_label.setText("")
        self.timing_label.setText("")
        self._set_controls_enabled(False)

    def set_frames(self, frames: tuple[EvolutionFrame, ...]) -> None:
        self.stop()
        self._frames = frames
        last = max(0, len(frames) - 1)
        self.slider.blockSignals(True)
        self.slider.setRange(0, last)
        self.slider.setValue(last)
        self.slider.blockSignals(False)
        self._set_controls_enabled(len(frames) > 0)
        self._update_labels(last)

    def jump_to_pass_name(self, pass_name: str) -> bool:
        """Jump to a milestone matching ``pass_name`` if recorded."""

        for index, frame in enumerate(self._frames):
            if frame.name == pass_name:
                self.stop()
                self.slider.setValue(index)
                return True
        return False

    def jump_to_final(self) -> None:
        if not self._frames:
            return
        self.stop()
        self.slider.setValue(len(self._frames) - 1)

    def step(self, delta: int) -> None:
        if not self._frames:
            return
        self.stop()
        target = max(0, min(len(self._frames) - 1, self.slider.value() + delta))
        self.slider.setValue(target)

    def toggle_play(self) -> None:
        if len(self._frames) < 2:
            return
        if self._playing:
            self.stop()
            return
        self._playing = True
        self.play_button.setText("Pause")
        if self.slider.value() >= len(self._frames) - 1:
            self._direction = -1
        elif self.slider.value() <= 0:
            self._direction = 1
        self._advance()

    def stop(self) -> None:
        self._playing = False
        self._timer.stop()
        self.play_button.setText("Play")

    def _advance(self) -> None:
        if not self._playing or len(self._frames) < 2:
            return
        target = self.slider.value() + self._direction
        endpoint = False
        if target >= len(self._frames):
            self._direction = -1
            target = len(self._frames) - 2
            endpoint = True
        elif target < 0:
            self._direction = 1
            target = 1
            endpoint = True
        self.slider.setValue(target)
        self._timer.start(950 if endpoint else 380)

    def _on_slider_changed(self, index: int) -> None:
        self._update_labels(index)
        self.frame_changed.emit(index)

    def _update_labels(self, index: int) -> None:
        if not self._frames:
            return
        frame = self._frames[max(0, min(index, len(self._frames) - 1))]
        self.counter_label.setText(f"{index + 1:02d}/{len(self._frames):02d}")
        self.pass_label.setText(frame.name)
        self.phase_label.setText(f"· {frame.phase}")
        self.timing_label.setText(f"{frame.elapsed_ms:.1f} ms")

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.prev_button.setEnabled(enabled)
        self.play_button.setEnabled(enabled and len(self._frames) >= 2)
        self.next_button.setEnabled(enabled)
        self.slider.setEnabled(enabled)
