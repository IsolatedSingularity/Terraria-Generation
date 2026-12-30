"""Hardware-accelerated detail viewport, split-comparison mapper, and floating hover HUD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PySide6 import QtCore, QtGui, QtWidgets

from terraexplorer.config import WorldScale
from terraexplorer.model import GeneratedWorld
from terraexplorer.render import render_region, render_world
from terraexplorer.tiles import BIOME_NAMES, TILE_STYLES, Biome, Liquid, Tile, Wall
from terraexplorer.ui.theme import DARK_PALETTE, ThemePalette, mono_font
from terraexplorer.ui.worker import pil_to_qpixmap

ViewMode = Literal["Current", "Previous", "Split"]


def depth_layer_name(world: GeneratedWorld, y: int) -> str:
    """Classify a tile row into its Terraria-inspired depth band."""

    if y < max(1, int(world.layers.world_surface * 0.42)):
        return "Space"
    if y < world.layers.world_surface:
        return "Surface"
    if y < world.layers.rock_layer:
        return "Underground"
    if y < world.layers.underworld:
        return "Cavern"
    return "Underworld"


@dataclass(frozen=True, slots=True)
class ScenePanel:
    """Maps one world's tile grid onto a rectangle inside QGraphicsScene space."""

    world: GeneratedWorld
    side_label: str
    scene_x: float
    scene_y: float
    scene_w: float
    scene_h: float

    def contains(self, sx: float, sy: float) -> bool:
        return (
            self.scene_x <= sx < self.scene_x + self.scene_w
            and self.scene_y <= sy < self.scene_y + self.scene_h
        )

    def scene_to_tile(self, sx: float, sy: float) -> tuple[int, int]:
        height, width = self.world.shape
        tx = int((sx - self.scene_x) / max(1e-6, self.scene_w) * width)
        ty = int((sy - self.scene_y) / max(1e-6, self.scene_h) * height)
        tx = max(0, min(width - 1, tx))
        ty = max(0, min(height - 1, ty))
        return tx, ty


@dataclass(frozen=True, slots=True)
class TileProbeResult:
    kind: Literal["tile", "divider", "outside", "history"]
    side_label: str = ""
    x: int = 0
    y: int = 0
    tile: Tile = Tile.AIR
    wall: Wall = Wall.NONE
    biome: Biome = Biome.SKY
    liquid: Liquid = Liquid.NONE
    liquid_amount: int = 0
    depth_layer: str = ""
    tile_color: str = "#111827"
    world_seed: str = ""


@dataclass(frozen=True, slots=True)
class ViewportSceneLayout:
    """Pure coordinate transform for Current, Previous, and Split comparison views.

    In single-world mode, 1 scene unit equals 1 world tile.
    In Split comparison mode (``Previous | divider | Current``), both worlds
    share a common scene height ``H = max(prev_h, curr_h)`` so even mismatched
    Preview (240x140) vs Small (4200x1200) comparisons stay side-by-side and
    every hover/click resolves strictly to its true source world and tile.
    """

    mode: ViewMode
    panels: tuple[ScenePanel, ...]
    divider_x0: float | None = None
    divider_x1: float | None = None
    scene_width: float = 0.0
    scene_height: float = 0.0

    @classmethod
    def build(
        cls,
        mode: ViewMode,
        current_world: GeneratedWorld | None,
        previous_world: GeneratedWorld | None,
    ) -> ViewportSceneLayout:
        if mode == "Split" and current_world is not None and previous_world is not None:
            ph, pw = previous_world.shape
            ch, cw = current_world.shape
            scene_h = float(max(ph, ch))
            prev_w = float(pw) * (scene_h / float(ph))
            curr_w = float(cw) * (scene_h / float(ch))
            divider_w = max(8.0, round(scene_h * 0.008))
            left = ScenePanel(previous_world, "Previous", 0.0, 0.0, prev_w, scene_h)
            right = ScenePanel(current_world, "Current", prev_w + divider_w, 0.0, curr_w, scene_h)
            return cls(
                mode="Split",
                panels=(left, right),
                divider_x0=prev_w,
                divider_x1=prev_w + divider_w,
                scene_width=prev_w + divider_w + curr_w,
                scene_height=scene_h,
            )

        active = previous_world if (mode == "Previous" and previous_world is not None) else None
        if active is None:
            active = current_world
        if active is None:
            return cls(mode=mode, panels=())
        h, w = active.shape
        label = "Previous" if (mode == "Previous" and previous_world is not None) else "Current"
        panel = ScenePanel(active, label, 0.0, 0.0, float(w), float(h))
        return cls(
            mode=mode,
            panels=(panel,),
            scene_width=float(w),
            scene_height=float(h),
        )

    def panel_for(self, side_label: str) -> ScenePanel | None:
        for panel in self.panels:
            if panel.side_label == side_label:
                return panel
        return self.panels[0] if self.panels else None

    def probe(
        self,
        sx: float,
        sy: float,
        *,
        showing_history: bool = False,
    ) -> TileProbeResult:
        if showing_history and self.mode == "Current":
            return TileProbeResult(kind="history")
        if self.divider_x0 is not None and self.divider_x1 is not None:
            if self.divider_x0 <= sx < self.divider_x1 and 0.0 <= sy < self.scene_height:
                return TileProbeResult(kind="divider")
        for panel in self.panels:
            if panel.contains(sx, sy):
                tx, ty = panel.scene_to_tile(sx, sy)
                world = panel.world
                tile = Tile(int(world.tiles[ty, tx]))
                wall = Wall(int(world.walls[ty, tx]))
                biome = Biome(int(world.biomes[ty, tx]))
                liquid = Liquid(int(world.liquid_kind[ty, tx]))
                amount = int(world.liquid_amount[ty, tx])
                return TileProbeResult(
                    kind="tile",
                    side_label=panel.side_label,
                    x=tx,
                    y=ty,
                    tile=tile,
                    wall=wall,
                    biome=biome,
                    liquid=liquid,
                    liquid_amount=amount,
                    depth_layer=depth_layer_name(world, ty),
                    tile_color=TILE_STYLES[tile].color,
                    world_seed=str(world.config.seed),
                )
        return TileProbeResult(kind="outside")


class HoverTileHud(QtWidgets.QFrame):
    """Floating glass telemetry pill anchored inside the bottom-left of the viewport."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HoverHud")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 12, 6)
        layout.setSpacing(2)

        top_row = QtWidgets.QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(7)

        self.swatch = QtWidgets.QFrame()
        self.swatch.setFixedSize(11, 11)
        self.swatch.setStyleSheet("background-color: #1c2330; border: 1px solid #475569;")

        self.primary_label = QtWidgets.QLabel("Hover map to inspect tiles")
        self.primary_label.setObjectName("MonoLabel")

        self.pin_badge = QtWidgets.QLabel("")
        self.pin_badge.setObjectName("MutedLabel")

        top_row.addWidget(self.swatch)
        top_row.addWidget(self.primary_label)
        top_row.addWidget(self.pin_badge)
        top_row.addStretch(1)

        self.secondary_label = QtWidgets.QLabel("Click to pin · Drag to pan · Scroll to zoom")
        self.secondary_label.setObjectName("MutedLabel")

        layout.addLayout(top_row)
        layout.addWidget(self.secondary_label)
        self.adjustSize()

    def show_probe(self, result: TileProbeResult, *, pinned: bool = False) -> None:
        if result.kind == "history":
            self.swatch.setStyleSheet("background-color: #d99b43; border: 1px solid #475569;")
            self.primary_label.setText("Evolution playback frame")
            self.pin_badge.setText("")
            self.secondary_label.setText("Scrub to the final milestone to inspect live tile state")
        elif result.kind == "divider":
            self.swatch.setStyleSheet("background-color: #d99b43; border: 1px solid #475569;")
            self.primary_label.setText("Comparison divider")
            self.pin_badge.setText("")
            self.secondary_label.setText("Left: Previous world · Right: Current world")
        elif result.kind == "tile":
            self.swatch.setStyleSheet(
                f"background-color: {result.tile_color}; border: 1px solid #94a3b8;"
            )
            tile_name = TILE_STYLES[result.tile].name
            side_prefix = f"[{result.side_label}] " if result.side_label else ""
            self.primary_label.setText(
                f"{side_prefix}({result.x}, {result.y})  {tile_name}  ·  {result.depth_layer}"
            )
            self.pin_badge.setText("PINNED" if pinned else "")
            wall_name = result.wall.name.replace("_", " ").title()
            biome_name = BIOME_NAMES[result.biome]
            if result.liquid is Liquid.NONE or result.liquid_amount == 0:
                liquid_str = "Dry"
            else:
                liquid_str = f"{result.liquid.name.title()} {result.liquid_amount}/255"
            self.secondary_label.setText(
                f"Biome: {biome_name}  ·  Wall: {wall_name}  ·  Liquid: {liquid_str}"
            )
        else:
            self.swatch.setStyleSheet("background-color: #1c2330; border: 1px solid #475569;")
            self.primary_label.setText("Hover map to inspect tiles")
            self.pin_badge.setText("")
            self.secondary_label.setText("Click to pin · Drag to pan · Scroll to zoom")
        self.adjustSize()


class WorldDetailView(QtWidgets.QGraphicsView):
    """Interactive world viewport with cursor-anchored zoom and on-demand 4x pixel art."""

    viewport_tiles_changed = QtCore.Signal(object)  # QRectF in current-world tile coords or None
    zoom_changed = QtCore.Signal(float)
    tile_probed = QtCore.Signal(object)  # TileProbeResult

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self.setMouseTracking(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)

        self._palette: ThemePalette = DARK_PALETTE
        self._layout = ViewportSceneLayout(mode="Current", panels=())
        self._current_world: GeneratedWorld | None = None
        self._previous_world: GeneratedWorld | None = None
        self._view_mode: ViewMode = "Current"
        self._showing_history: bool = False
        self._biome_overlay: bool = False
        self._layer_lines: bool = True
        self._markers: bool = True
        self._subtile_detail_enabled: bool = True

        self._base_items: list[QtWidgets.QGraphicsPixmapItem] = []
        self._detail_item: QtWidgets.QGraphicsPixmapItem | None = None
        self._detail_key: tuple[int, int, int, int, int] | None = None

        self._dragging: bool = False
        self._drag_origin: QtCore.QPoint = QtCore.QPoint()
        self._drag_moved: bool = False
        self._pinned_probe: TileProbeResult | None = None
        self._last_probe: TileProbeResult = TileProbeResult(kind="outside")

        self.hud = HoverTileHud(self.viewport())
        self.hud.show()

        self._detail_timer = QtCore.QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(95)
        self._detail_timer.timeout.connect(self.refresh_subtile_detail_now)

        self.horizontalScrollBar().valueChanged.connect(self._on_view_transformed)
        self.verticalScrollBar().valueChanged.connect(self._on_view_transformed)

    @property
    def scene_layout(self) -> ViewportSceneLayout:
        return self._layout

    @property
    def last_probe(self) -> TileProbeResult:
        return self._last_probe

    @property
    def zoom_factor(self) -> float:
        return float(self.transform().m11())

    def set_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(palette.bg_canvas)))
        self._position_hud()
        self.viewport().update()

    def set_render_options(
        self,
        *,
        biome_overlay: bool,
        layer_lines: bool,
        markers: bool,
        subtile_detail: bool,
    ) -> None:
        self._biome_overlay = biome_overlay
        self._layer_lines = layer_lines
        self._markers = markers
        self._subtile_detail_enabled = subtile_detail
        self._clear_detail_overlay()

    def display_world_scene(
        self,
        mode: ViewMode,
        current_world: GeneratedWorld | None,
        previous_world: GeneratedWorld | None,
        *,
        current_pixmap: QtGui.QPixmap | None,
        previous_pixmap: QtGui.QPixmap | None = None,
        showing_history: bool = False,
        preserve_camera: bool = True,
    ) -> None:
        prev_center: QtCore.QPointF | None = None
        prev_zoom = self.zoom_factor
        if preserve_camera and self._layout.panels:
            prev_center = self.mapToScene(self.viewport().rect().center())

        self._view_mode = mode
        self._current_world = current_world
        self._previous_world = previous_world
        self._showing_history = showing_history
        self._pinned_probe = None
        self._detail_timer.stop()
        self._scene.clear()
        self._base_items.clear()
        self._detail_item = None
        self._detail_key = None

        self._layout = ViewportSceneLayout.build(mode, current_world, previous_world)
        if not self._layout.panels:
            self._scene.setSceneRect(0, 0, 1, 1)
            self.hud.show_probe(TileProbeResult(kind="outside"))
            self.viewport_tiles_changed.emit(None)
            return

        self._scene.setSceneRect(0.0, 0.0, self._layout.scene_width, self._layout.scene_height)

        if self._layout.mode == "Split" and len(self._layout.panels) == 2:
            left_panel, right_panel = self._layout.panels
            prev_pix = previous_pixmap or self._render_world_pixmap(left_panel.world)
            curr_pix = current_pixmap or self._render_world_pixmap(right_panel.world)
            self._add_panel_pixmap(left_panel, prev_pix)
            self._add_panel_pixmap(right_panel, curr_pix)
            assert self._layout.divider_x0 is not None and self._layout.divider_x1 is not None
            div_rect = QtCore.QRectF(
                self._layout.divider_x0,
                0.0,
                self._layout.divider_x1 - self._layout.divider_x0,
                self._layout.scene_height,
            )
            div_item = self._scene.addRect(
                div_rect,
                QtGui.QPen(QtCore.Qt.PenStyle.NoPen),
                QtGui.QBrush(QtGui.QColor(self._palette.divider)),
            )
            div_item.setZValue(5.0)
            self._add_split_badge(left_panel, f"PREVIOUS · {left_panel.world.config.seed}")
            self._add_split_badge(right_panel, f"CURRENT · {right_panel.world.config.seed}")
        else:
            panel = self._layout.panels[0]
            pix = (
                previous_pixmap
                if (mode == "Previous" and previous_pixmap is not None)
                else current_pixmap
            )
            if pix is None:
                pix = self._render_world_pixmap(panel.world)
            self._add_panel_pixmap(panel, pix)

        if preserve_camera and prev_center is not None and prev_zoom > 0.01:
            self.set_zoom(prev_zoom, emit=True)
            self.centerOn(prev_center)
        else:
            self.fit_scene()

        self._on_view_transformed()
        self._schedule_detail_refresh()

    def _render_world_pixmap(self, world: GeneratedWorld) -> QtGui.QPixmap:
        scale = 4 if world.config.scale is WorldScale.PREVIEW else 1
        pil_img = render_world(
            world,
            scale,
            biome_overlay=self._biome_overlay,
            layer_lines=self._layer_lines,
            markers=self._markers,
        )
        return pil_to_qpixmap(pil_img)

    def _add_panel_pixmap(self, panel: ScenePanel, pixmap: QtGui.QPixmap) -> None:
        item = self._scene.addPixmap(pixmap)
        item.setPos(panel.scene_x, panel.scene_y)
        sx = panel.scene_w / max(1, pixmap.width())
        sy = panel.scene_h / max(1, pixmap.height())
        item.setTransform(QtGui.QTransform.fromScale(sx, sy))
        item.setTransformationMode(QtCore.Qt.TransformationMode.FastTransformation)
        item.setZValue(0.0)
        self._base_items.append(item)

    def _add_split_badge(self, panel: ScenePanel, text: str) -> None:
        badge = self._scene.addSimpleText(text)
        badge.setFont(mono_font(10, bold=True))
        badge.setBrush(QtGui.QBrush(QtGui.QColor("#e6edf6")))
        badge.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        badge.setPos(panel.scene_x + 12.0, panel.scene_y + 10.0)
        badge.setZValue(10.0)

    def fit_scene(self) -> None:
        if self._layout.scene_width <= 0 or self._layout.scene_height <= 0:
            return
        self.resetTransform()
        self.fitInView(
            self._scene.sceneRect(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
        )
        self._sync_pixmap_filtering()
        self._on_view_transformed()
        self._schedule_detail_refresh()

    def set_zoom(self, factor: float, *, emit: bool = True) -> None:
        clamped = max(0.15, min(16.0, float(factor)))
        center = self.mapToScene(self.viewport().rect().center())
        self.resetTransform()
        self.scale(clamped, clamped)
        self.centerOn(center)
        self._sync_pixmap_filtering()
        if emit:
            self._on_view_transformed()
        self._schedule_detail_refresh()

    def zoom_by(self, multiplier: float) -> None:
        current = self.zoom_factor
        target = max(0.15, min(16.0, current * multiplier))
        if abs(target - current) < 1e-4:
            return
        ratio = target / max(1e-6, current)
        self.scale(ratio, ratio)
        self._sync_pixmap_filtering()
        self._on_view_transformed()
        self._schedule_detail_refresh()

    def focus_on_tile(self, tx: float, ty: float, *, zoom: float | None = None) -> None:
        panel = self._layout.panel_for("Current")
        if panel is None:
            return
        height, width = panel.world.shape
        sx = panel.scene_x + (max(0.0, min(float(width), tx)) / max(1, width)) * panel.scene_w
        sy = panel.scene_y + (max(0.0, min(float(height), ty)) / max(1, height)) * panel.scene_h
        if zoom is not None:
            clamped = max(0.15, min(16.0, float(zoom)))
            self.resetTransform()
            self.scale(clamped, clamped)
            self._sync_pixmap_filtering()
        self.centerOn(sx, sy)
        self._on_view_transformed()
        self._schedule_detail_refresh()

    def center_on_tile(self, tx: float, ty: float) -> None:
        self.focus_on_tile(tx, ty, zoom=None)

    def probe_at_scene(self, sx: float, sy: float) -> TileProbeResult:
        return self._layout.probe(sx, sy, showing_history=self._showing_history)

    def probe_at_viewport(self, pos: QtCore.QPoint) -> TileProbeResult:
        scene_pt = self.mapToScene(pos)
        return self.probe_at_scene(scene_pt.x(), scene_pt.y())

    def visible_current_tile_rect(self) -> QtCore.QRectF | None:
        panel = self._layout.panel_for("Current")
        if panel is None:
            return None
        vp_scene = self.mapToScene(self.viewport().rect()).boundingRect()
        panel_rect = QtCore.QRectF(panel.scene_x, panel.scene_y, panel.scene_w, panel.scene_h)
        inter = vp_scene.intersected(panel_rect)
        if inter.isEmpty():
            return None
        height, width = panel.world.shape
        x0 = (inter.left() - panel.scene_x) / max(1e-6, panel.scene_w) * width
        y0 = (inter.top() - panel.scene_y) / max(1e-6, panel.scene_h) * height
        x1 = (inter.right() - panel.scene_x) / max(1e-6, panel.scene_w) * width
        y1 = (inter.bottom() - panel.scene_y) / max(1e-6, panel.scene_h) * height
        return QtCore.QRectF(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))

    def _sync_pixmap_filtering(self) -> None:
        mode = (
            QtCore.Qt.TransformationMode.FastTransformation
            if self.zoom_factor >= 0.95
            else QtCore.Qt.TransformationMode.SmoothTransformation
        )
        for item in self._base_items:
            item.setTransformationMode(mode)

    def _clear_detail_overlay(self) -> None:
        if self._detail_item is not None:
            self._scene.removeItem(self._detail_item)
            self._detail_item = None
            self._detail_key = None

    def _schedule_detail_refresh(self) -> None:
        self._detail_timer.stop()
        if not self._can_use_subtile_detail():
            self._clear_detail_overlay()
            return
        self._detail_timer.start()

    def _can_use_subtile_detail(self) -> bool:
        if (
            not self._subtile_detail_enabled
            or self._showing_history
            or self._view_mode == "Split"
            or not self._layout.panels
        ):
            return False
        world = self._layout.panels[0].world
        return world.config.scale is WorldScale.SMALL and self.zoom_factor >= 1.9

    def refresh_subtile_detail_now(self) -> None:
        """Render crisp world-locked 4x4 procedural pixel art over the visible region."""

        if not self._can_use_subtile_detail():
            self._clear_detail_overlay()
            return
        panel = self._layout.panels[0]
        world = panel.world
        vis = self.mapToScene(self.viewport().rect()).boundingRect()
        pad = 12
        x0 = max(0, int(vis.left()) - pad)
        y0 = max(0, int(vis.top()) - pad)
        x1 = min(world.shape[1], int(vis.right()) + pad + 1)
        y1 = min(world.shape[0], int(vis.bottom()) + pad + 1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            self._clear_detail_overlay()
            return
        # Cap tile count so on-demand rendering stays responsive on huge displays.
        if (x1 - x0) * (y1 - y0) > 220_000:
            self._clear_detail_overlay()
            return
        sub_scale = 3 if self.zoom_factor < 3.4 else 4
        key = (x0, y0, x1, y1, sub_scale)
        if key == self._detail_key and self._detail_item is not None:
            return
        pil_img = render_region(
            world,
            x0,
            y0,
            x1,
            y1,
            scale=sub_scale,
            biome_overlay=self._biome_overlay,
            layer_lines=self._layer_lines,
            markers=self._markers,
            material_texture=True,
        )
        pix = pil_to_qpixmap(pil_img)
        self._clear_detail_overlay()
        item = self._scene.addPixmap(pix)
        item.setPos(float(x0), float(y0))
        inv = 1.0 / float(sub_scale)
        item.setTransform(QtGui.QTransform.fromScale(inv, inv))
        item.setTransformationMode(QtCore.Qt.TransformationMode.FastTransformation)
        item.setZValue(2.0)
        self._detail_item = item
        self._detail_key = key

    def _on_view_transformed(self) -> None:
        self.zoom_changed.emit(self.zoom_factor)
        self.viewport_tiles_changed.emit(self.visible_current_tile_rect())
        self._position_hud()
        if self._can_use_subtile_detail():
            self._detail_timer.start()

    def _position_hud(self) -> None:
        vp = self.viewport().rect()
        self.hud.adjustSize()
        margin = 10
        y = max(margin, vp.height() - self.hud.height() - margin)
        self.hud.move(margin, y)
        self.hud.raise_()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_hud()
        self._on_view_transformed()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.zoom_by(1.18 if delta > 0 else (1.0 / 1.18))
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() in (
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.MiddleButton,
        ):
            self._dragging = True
            self._drag_origin = event.position().toPoint()
            self._drag_moved = False
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pt = event.position().toPoint()
        if self._dragging:
            delta = pt - self._drag_origin
            if abs(delta.x()) > 3 or abs(delta.y()) > 3:
                self._drag_moved = True
            self._drag_origin = pt
            hbar = self.horizontalScrollBar()
            vbar = self.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())
            event.accept()
            return

        result = self.probe_at_viewport(pt)
        self._last_probe = result
        if self._pinned_probe is None:
            self.hud.show_probe(result, pinned=False)
            self._position_hud()
        self.tile_probed.emit(result)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging and event.button() in (
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.MiddleButton,
        ):
            self._dragging = False
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            if not self._drag_moved and event.button() == QtCore.Qt.MouseButton.LeftButton:
                result = self.probe_at_viewport(event.position().toPoint())
                self._last_probe = result
                if result.kind == "tile":
                    if (
                        self._pinned_probe is not None
                        and self._pinned_probe.x == result.x
                        and self._pinned_probe.y == result.y
                        and self._pinned_probe.side_label == result.side_label
                    ):
                        self._pinned_probe = None
                        self.hud.show_probe(result, pinned=False)
                    else:
                        self._pinned_probe = result
                        self.hud.show_probe(result, pinned=True)
                else:
                    self._pinned_probe = None
                    self.hud.show_probe(result, pinned=False)
                self._position_hud()
                self.tile_probed.emit(result)
            self._schedule_detail_refresh()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        if self._pinned_probe is None:
            self.hud.show_probe(TileProbeResult(kind="outside"), pinned=False)
            self._position_hud()
        super().leaveEvent(event)
