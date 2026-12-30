"""Full-width true-aspect panoramic minimap and landmark jump pill bar."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from terraexplorer.model import GeneratedWorld, StructureMarker
from terraexplorer.ui.theme import DARK_PALETTE, ThemePalette, mono_font

LANDMARK_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("Spawn", "Spawn", "#f4d06f"),
    ("Dungeon", "Dungeon", "#6ea3e2"),
    ("Temple", "Jungle temple", "#e0a85a"),
    ("Aether", "Aether", "#c9a0ef"),
    ("Trees", "Living tree", "#71c16b"),
    ("Islands", "Floating island", "#9bc6e5"),
    ("Pyramid", "Pyramid", "#e1ba6e"),
    ("Underworld", "__underworld__", "#ef6262"),
)

_PIN_COLORS: dict[str, str] = {
    "Spawn": "#f4d06f",
    "Dungeon": "#6ea3e2",
    "Jungle temple": "#e0a85a",
    "Aether": "#c9a0ef",
    "Living tree": "#71c16b",
    "Floating island": "#9bc6e5",
    "Pyramid": "#e1ba6e",
}


class PanoramicMinimap(QtWidgets.QWidget):
    """True-aspect full-world overview with draggable camera box and clickable pins."""

    camera_center_requested = QtCore.Signal(float, float)
    landmark_clicked = QtCore.Signal(object)  # StructureMarker

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(110)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self._palette: ThemePalette = DARK_PALETTE
        self._pixmap: QtGui.QPixmap | None = None
        self._world_size: tuple[int, int] = (4200, 1200)
        self._camera_rect_tiles: QtCore.QRectF | None = None
        self._markers: list[StructureMarker] = []
        self._show_pins: bool = True
        self._image_rect: QtCore.QRectF = QtCore.QRectF()
        self._dragging: bool = False
        self._hovered_marker: StructureMarker | None = None

    @property
    def image_rect(self) -> QtCore.QRectF:
        return self._image_rect

    def set_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.update()

    def set_world_overview(
        self,
        world: GeneratedWorld | None,
        pixmap: QtGui.QPixmap | None,
        *,
        show_pins: bool = True,
    ) -> None:
        self._pixmap = pixmap
        self._show_pins = show_pins
        if world is None:
            self._world_size = (4200, 1200)
            self._markers = []
            self._camera_rect_tiles = None
        else:
            self._world_size = (world.shape[1], world.shape[0])
            self._markers = [m for m in world.structures if m.kind in _PIN_COLORS]
        self._recompute_image_rect()
        self.update()

    def set_show_pins(self, show: bool) -> None:
        self._show_pins = show
        self.update()

    def set_camera_rect(self, tile_rect: QtCore.QRectF | None) -> None:
        self._camera_rect_tiles = tile_rect
        self.update()

    def tile_to_widget(self, tx: float, ty: float) -> QtCore.QPointF:
        world_w, world_h = self._world_size
        if world_w <= 0 or world_h <= 0 or self._image_rect.isEmpty():
            return QtCore.QPointF(0.0, 0.0)
        nx = max(0.0, min(1.0, tx / world_w))
        ny = max(0.0, min(1.0, ty / world_h))
        return QtCore.QPointF(
            self._image_rect.left() + nx * self._image_rect.width(),
            self._image_rect.top() + ny * self._image_rect.height(),
        )

    def widget_to_tile(self, pos: QtCore.QPointF) -> tuple[float, float] | None:
        if self._image_rect.isEmpty():
            return None
        world_w, world_h = self._world_size
        rx = (pos.x() - self._image_rect.left()) / max(1.0, self._image_rect.width())
        ry = (pos.y() - self._image_rect.top()) / max(1.0, self._image_rect.height())
        if not (-0.02 <= rx <= 1.02 and -0.02 <= ry <= 1.02):
            return None
        tx = max(0.0, min(float(world_w), rx * world_w))
        ty = max(0.0, min(float(world_h), ry * world_h))
        return tx, ty

    def _recompute_image_rect(self) -> None:
        avail_w = max(1.0, float(self.width()) - 4.0)
        avail_h = max(1.0, float(self.height()) - 4.0)
        world_w, world_h = self._world_size
        aspect = world_w / max(1.0, float(world_h))
        if avail_w / avail_h >= aspect:
            draw_h = avail_h
            draw_w = draw_h * aspect
        else:
            draw_w = avail_w
            draw_h = draw_w / aspect
        left = (float(self.width()) - draw_w) * 0.5
        top = (float(self.height()) - draw_h) * 0.5
        self._image_rect = QtCore.QRectF(left, top, draw_w, draw_h)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._recompute_image_rect()

    def _marker_at(self, pos: QtCore.QPointF) -> StructureMarker | None:
        if not self._show_pins or not self._markers or self._image_rect.isEmpty():
            return None
        best: StructureMarker | None = None
        best_dist = 81.0  # 9px hit radius squared
        for marker in self._markers:
            cx = marker.x + marker.width * 0.5
            cy = marker.y + marker.height * 0.5
            pt = self.tile_to_widget(cx, cy)
            dx = pt.x() - pos.x()
            dy = pt.y() - pos.y()
            d2 = dx * dx + dy * dy
            if d2 <= best_dist:
                best_dist = d2
                best = marker
        return best

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = event.position()
            hit_marker = self._marker_at(pos)
            if hit_marker is not None:
                self.landmark_clicked.emit(hit_marker)
                event.accept()
                return
            coords = self.widget_to_tile(pos)
            if coords is not None:
                self._dragging = True
                self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
                self.camera_center_requested.emit(coords[0], coords[1])
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        if self._dragging:
            coords = self.widget_to_tile(pos)
            if coords is not None:
                self.camera_center_requested.emit(coords[0], coords[1])
            event.accept()
            return
        hit = self._marker_at(pos)
        if hit is not self._hovered_marker:
            self._hovered_marker = hit
            if hit is not None:
                cx = int(hit.x + hit.width / 2)
                cy = int(hit.y + hit.height / 2)
                self.setToolTip(f"{hit.kind} ({cx}, {cy}) — click to focus")
                self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            else:
                self.setToolTip("Click or drag to pan detail viewport")
                in_img = self._image_rect.contains(pos)
                self.setCursor(
                    QtCore.Qt.CursorShape.OpenHandCursor
                    if in_img
                    else QtCore.Qt.CursorShape.ArrowCursor
                )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QtGui.QColor(self._palette.bg_canvas))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QtGui.QColor(self._palette.text_muted))
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                "Panoramic world overview awaiting generation...",
            )
            return

        self._recompute_image_rect()
        target = self._image_rect
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(target, self._pixmap, QtCore.QRectF(self._pixmap.rect()))

        # Subtle frame hairline around exact panoramic map bounds
        painter.setPen(QtGui.QPen(QtGui.QColor(self._palette.border), 1.0))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(target.adjusted(0.5, 0.5, -0.5, -0.5))

        # Highlight active camera window with soft vignette outside
        if self._camera_rect_tiles is not None and not self._camera_rect_tiles.isEmpty():
            world_w, world_h = self._world_size
            cl = max(0.0, min(float(world_w), self._camera_rect_tiles.left()))
            ct = max(0.0, min(float(world_h), self._camera_rect_tiles.top()))
            cr = max(cl, min(float(world_w), self._camera_rect_tiles.right()))
            cb = max(ct, min(float(world_h), self._camera_rect_tiles.bottom()))
            tl = self.tile_to_widget(cl, ct)
            br = self.tile_to_widget(cr, cb)
            cam_rect = QtCore.QRectF(tl, br)
            if cam_rect.width() < 6.0:
                cam_rect.adjust(-3.0, 0.0, 3.0, 0.0)
            if cam_rect.height() < 6.0:
                cam_rect.adjust(0.0, -3.0, 0.0, 3.0)
            cam_rect = cam_rect.intersected(target)

            # Dim non-visible panorama area slightly when zoomed into a sub-region
            coverage = (cam_rect.width() * cam_rect.height()) / max(
                1.0, target.width() * target.height()
            )
            if coverage < 0.94:
                dim = QtGui.QColor(8, 11, 16, 105)
                clip_path = QtGui.QPainterPath()
                clip_path.addRect(target)
                hole = QtGui.QPainterPath()
                hole.addRect(cam_rect)
                painter.fillPath(clip_path.subtracted(hole), dim)

            accent = QtGui.QColor(self._palette.accent)
            glow = QtGui.QColor(accent)
            glow.setAlpha(42)
            painter.setPen(QtGui.QPen(accent, 1.8))
            painter.setBrush(glow if coverage < 0.2 else QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRect(cam_rect)

        # Draw crisp interactive pins for principal landmarks
        if self._show_pins and self._markers:
            for marker in self._markers:
                cx = marker.x + marker.width * 0.5
                cy = marker.y + marker.height * 0.5
                pt = self.tile_to_widget(cx, cy)
                color = QtGui.QColor(_PIN_COLORS.get(marker.kind, "#e6edf6"))
                is_hovered = marker is self._hovered_marker
                r = 5.0 if is_hovered else 3.4
                painter.setPen(QtGui.QPen(QtGui.QColor("#0c0f14"), 1.5))
                painter.setBrush(color)
                painter.drawEllipse(pt, r, r)

        # Subtle badge in top-left corner showing panoramic scale & aspect
        world_w, world_h = self._world_size
        badge_text = f"OVERVIEW  {world_w}×{world_h}"
        font = mono_font(8)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        tw = fm.horizontalAdvance(badge_text) + 12
        badge_rect = QtCore.QRectF(target.left() + 6, target.top() + 5, tw, 18)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(12, 15, 20, 185))
        painter.drawRoundedRect(badge_rect, 3.0, 3.0)
        painter.setPen(QtGui.QColor("#cbd5e1"))
        painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, badge_text)


class LandmarkJumpBar(QtWidgets.QFrame):
    """Slim horizontal pill strip for instant camera jumps to major world landmarks."""

    jump_requested = QtCore.Signal(str)  # marker kind or "__underworld__"

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LandmarkBar")
        self.setFixedHeight(32)
        self._buttons: dict[str, QtWidgets.QPushButton] = {}

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 3, 10, 3)
        layout.setSpacing(5)

        prefix = QtWidgets.QLabel("JUMP")
        prefix.setObjectName("SectionHeading")
        prefix.setStyleSheet("padding-top: 0px;")
        layout.addWidget(prefix)

        for label, kind, dot_hex in LANDMARK_CATALOG:
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("LandmarkPill")
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.setIcon(self._dot_icon(dot_hex))
            btn.setIconSize(QtCore.QSize(8, 8))
            btn.clicked.connect(lambda _checked=False, k=kind: self.jump_requested.emit(k))
            btn.setEnabled(False)
            self._buttons[kind] = btn
            layout.addWidget(btn)

        layout.addStretch(1)

    @staticmethod
    def _dot_icon(hex_color: str) -> QtGui.QIcon:
        pix = QtGui.QPixmap(8, 8)
        pix.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pix)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(hex_color))
        painter.drawEllipse(1, 1, 6, 6)
        painter.end()
        return QtGui.QIcon(pix)

    def update_available(self, markers: Sequence[StructureMarker], has_world: bool) -> None:
        counts: dict[str, int] = {}
        for marker in markers:
            counts[marker.kind] = counts.get(marker.kind, 0) + 1
        for label, kind, _ in LANDMARK_CATALOG:
            btn = self._buttons[kind]
            if kind == "__underworld__":
                btn.setEnabled(has_world)
                btn.setText(label)
                btn.setToolTip("Center viewport on the Underworld lava basin")
                continue
            count = counts.get(kind, 0)
            btn.setEnabled(has_world and count > 0)
            if count > 1:
                btn.setText(f"{label} ({count})")
                btn.setToolTip(f"Cycle through {count} {label.lower()} locations")
            else:
                btn.setText(label)
                btn.setToolTip(
                    f"Focus on {label}" if count == 1 else f"No {label.lower()} in current world"
                )
