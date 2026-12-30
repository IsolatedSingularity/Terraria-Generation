"""Editorial obsidian/slate dark & daylight studio themes for TerraExplorer Qt UI."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from enum import StrEnum

from PySide6 import QtCore, QtGui, QtWidgets


def configure_offscreen_fonts() -> None:
    """Ensure Qt's offscreen platform plugin discovers system fonts on Windows."""

    if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        if os.path.isdir(win_fonts):
            os.environ.setdefault("QT_QPA_FONTDIR", win_fonts)


def mono_font(point_size: int = 9, *, bold: bool = False) -> QtGui.QFont:
    """Return the sharpest available tabular monospace font on the host OS."""

    families = set(QtGui.QFontDatabase.families())
    chosen = next(
        (
            name
            for name in ("Cascadia Mono", "JetBrains Mono", "Consolas", "DejaVu Sans Mono")
            if name in families
        ),
        "Consolas",
    )
    weight = QtGui.QFont.Weight.DemiBold if bold else QtGui.QFont.Weight.Normal
    font = QtGui.QFont(chosen, point_size, weight)
    font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
    return font


class StudioComboBox(QtWidgets.QComboBox):
    """QComboBox with a crisp vector-drawn chevron that works across QSS & offscreen."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        color = self.palette().color(QtGui.QPalette.ColorRole.PlaceholderText)
        if not color.isValid() or color.alpha() == 0:
            color = self.palette().color(QtGui.QPalette.ColorRole.Text)
            color.setAlpha(175)
        pen = QtGui.QPen(
            color,
            1.6,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        cx = float(self.width()) - 11.5
        cy = float(self.height()) * 0.5
        path = QtGui.QPainterPath()
        path.moveTo(cx - 3.5, cy - 1.5)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 3.5, cy - 1.5)
        painter.drawPath(path)
        painter.end()


class StudioStyle(QtWidgets.QProxyStyle):
    """Fusion-based proxy style painting crisp vector checkmarks & combo chevrons."""

    def __init__(self, palette: ThemePalette) -> None:
        super().__init__("Fusion")
        self._palette = palette

    def set_theme_palette(self, palette: ThemePalette) -> None:
        self._palette = palette

    def drawPrimitive(
        self,
        element: QtWidgets.QStyle.PrimitiveElement,
        option: QtWidgets.QStyleOption,
        painter: QtGui.QPainter,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        if element == QtWidgets.QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            rect = QtCore.QRectF(option.rect).adjusted(1.0, 1.0, -1.0, -1.0)
            checked = bool(option.state & QtWidgets.QStyle.StateFlag.State_On)
            enabled = bool(option.state & QtWidgets.QStyle.StateFlag.State_Enabled)
            hovered = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)

            painter.save()
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            if checked:
                fill = QtGui.QColor(self._palette.accent if enabled else self._palette.text_muted)
                border = fill
            else:
                fill = QtGui.QColor(self._palette.bg_elevated)
                border = QtGui.QColor(self._palette.accent if hovered else self._palette.text_muted)
            painter.setPen(QtGui.QPen(border, 1.2))
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 3.0, 3.0)

            if checked:
                check_pen = QtGui.QPen(
                    QtGui.QColor(self._palette.accent_text),
                    1.9,
                    QtCore.Qt.PenStyle.SolidLine,
                    QtCore.Qt.PenCapStyle.RoundCap,
                    QtCore.Qt.PenJoinStyle.RoundJoin,
                )
                painter.setPen(check_pen)
                x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
                path = QtGui.QPainterPath()
                path.moveTo(x + w * 0.22, y + h * 0.52)
                path.lineTo(x + w * 0.43, y + h * 0.74)
                path.lineTo(x + w * 0.80, y + h * 0.28)
                painter.drawPath(path)
            painter.restore()
            return

        if element == QtWidgets.QStyle.PrimitiveElement.PE_IndicatorArrowDown and isinstance(
            widget, QtWidgets.QComboBox
        ):
            painter.save()
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            cx = option.rect.center().x()
            cy = option.rect.center().y()
            pen = QtGui.QPen(
                QtGui.QColor(self._palette.text_secondary),
                1.5,
                QtCore.Qt.PenStyle.SolidLine,
                QtCore.Qt.PenCapStyle.RoundCap,
                QtCore.Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(pen)
            path = QtGui.QPainterPath()
            path.moveTo(cx - 3.5, cy - 1.5)
            path.lineTo(cx, cy + 2.2)
            path.lineTo(cx + 3.5, cy - 1.5)
            painter.drawPath(path)
            painter.restore()
            return

        super().drawPrimitive(element, option, painter, widget)


class ThemeMode(StrEnum):
    DARK = "dark"
    LIGHT = "light"


@dataclass(frozen=True, slots=True)
class ThemePalette:
    mode: ThemeMode
    bg_base: str
    bg_surface: str
    bg_elevated: str
    bg_hover: str
    bg_canvas: str
    border: str
    border_subtle: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_text: str
    danger: str
    danger_bg: str
    danger_text: str
    hud_bg: str
    hud_border: str
    badge_modeled: str
    badge_approx: str
    badge_doc: str
    divider: str


DARK_PALETTE = ThemePalette(
    mode=ThemeMode.DARK,
    bg_base="#0c0f14",
    bg_surface="#131820",
    bg_elevated="#1c2330",
    bg_hover="#252f40",
    bg_canvas="#080b10",
    border="#242d3d",
    border_subtle="#1b222f",
    text_primary="#e6edf6",
    text_secondary="#9aa8be",
    text_muted="#6f7e96",
    accent="#d99b43",
    accent_hover="#e4ab56",
    accent_pressed="#bf8533",
    accent_text="#0c0f14",
    danger="#c94a4a",
    danger_bg="#331a1f",
    danger_text="#fecaca",
    hud_bg="rgba(12, 15, 20, 232)",
    hud_border="#2c374b",
    badge_modeled="#4fd1c5",
    badge_approx="#e6b455",
    badge_doc="#8b9ab5",
    divider="#d99b43",
)

LIGHT_PALETTE = ThemePalette(
    mode=ThemeMode.LIGHT,
    bg_base="#edf1f7",
    bg_surface="#f8fafc",
    bg_elevated="#ffffff",
    bg_hover="#e2e8f0",
    bg_canvas="#dce3ee",
    border="#cbd5e1",
    border_subtle="#dde5ef",
    text_primary="#0f172a",
    text_secondary="#475569",
    text_muted="#64748b",
    accent="#b8741a",
    accent_hover="#9e6214",
    accent_pressed="#85510f",
    accent_text="#ffffff",
    danger="#b91c1c",
    danger_bg="#fee2e2",
    danger_text="#991b1b",
    hud_bg="rgba(248, 250, 252, 238)",
    hud_border="#cbd5e1",
    badge_modeled="#0f766e",
    badge_approx="#b45309",
    badge_doc="#64748b",
    divider="#b8741a",
)


def palette_for(mode: ThemeMode) -> ThemePalette:
    return LIGHT_PALETTE if mode is ThemeMode.LIGHT else DARK_PALETTE


def windows_colorref(color: str) -> int:
    """Convert ``#RRGGBB`` to the COLORREF byte order used by Windows DWM."""

    red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
    return red | (green << 8) | (blue << 16)


def apply_windows_title_bar(widget: QtWidgets.QWidget, palette: ThemePalette) -> bool:
    """Synchronize native Windows DWM caption chrome with the active studio theme."""

    if sys.platform != "win32" or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return False
    try:
        import ctypes
        import ctypes.wintypes

        hwnd = int(widget.winId())
        if hwnd <= 0:
            return False
        dwm_set = ctypes.windll.dwmapi.DwmSetWindowAttribute  # type: ignore[attr-defined]
        dwm_set.argtypes = [
            ctypes.wintypes.HWND,
            ctypes.wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.wintypes.DWORD,
        ]
        dwm_set.restype = ctypes.c_long
        dark_flag = ctypes.c_int(1 if palette.mode is ThemeMode.DARK else 0)
        dwm_set(hwnd, 20, ctypes.byref(dark_flag), ctypes.sizeof(dark_flag))
        caption = ctypes.c_int(windows_colorref(palette.bg_base))
        text = ctypes.c_int(windows_colorref(palette.text_primary))
        res = dwm_set(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
        dwm_set(hwnd, 36, ctypes.byref(text), ctypes.sizeof(text))
        return res == 0
    except (AttributeError, OSError, ValueError):
        return False


def build_qpalette(p: ThemePalette) -> QtGui.QPalette:
    """Build a matching QPalette so native Qt fallback metrics stay WCAG AA+."""

    qp = QtGui.QPalette()
    base = QtGui.QColor(p.bg_base)
    surface = QtGui.QColor(p.bg_surface)
    elevated = QtGui.QColor(p.bg_elevated)
    text = QtGui.QColor(p.text_primary)
    muted = QtGui.QColor(p.text_muted)
    accent = QtGui.QColor(p.accent)
    accent_text = QtGui.QColor(p.accent_text)

    qp.setColor(QtGui.QPalette.ColorRole.Window, base)
    qp.setColor(QtGui.QPalette.ColorRole.WindowText, text)
    qp.setColor(QtGui.QPalette.ColorRole.Base, elevated)
    qp.setColor(QtGui.QPalette.ColorRole.AlternateBase, surface)
    qp.setColor(QtGui.QPalette.ColorRole.ToolTipBase, elevated)
    qp.setColor(QtGui.QPalette.ColorRole.ToolTipText, text)
    qp.setColor(QtGui.QPalette.ColorRole.Text, text)
    qp.setColor(QtGui.QPalette.ColorRole.Button, elevated)
    qp.setColor(QtGui.QPalette.ColorRole.ButtonText, text)
    qp.setColor(QtGui.QPalette.ColorRole.Highlight, accent)
    qp.setColor(QtGui.QPalette.ColorRole.HighlightedText, accent_text)
    qp.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text, muted)
    qp.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.ButtonText, muted)
    return qp


def build_stylesheet(p: ThemePalette) -> str:
    """Generate the complete editorial QSS stylesheet for all studio controls."""

    return f"""
    QMainWindow, QWidget {{
        background-color: {p.bg_base};
        color: {p.text_primary};
        font-family: "Segoe UI", "Inter", "Cantarell", "DejaVu Sans", sans-serif;
        font-size: 12px;
    }}

    /* Header & Surface Containers */
    QFrame#StudioHeader {{
        background-color: {p.bg_surface};
        border-bottom: 1px solid {p.border};
    }}
    QFrame#SideDrawer {{
        background-color: {p.bg_surface};
        border-right: 1px solid {p.border};
    }}
    QFrame#InspectorDrawer {{
        background-color: {p.bg_surface};
        border-left: 1px solid {p.border};
    }}
    QFrame#ViewportToolbar, QFrame#LandmarkBar, QFrame#TimelineBar {{
        background-color: {p.bg_surface};
        border-top: 1px solid {p.border};
        border-bottom: 1px solid {p.border};
    }}
    QFrame#StatusStrip {{
        background-color: {p.bg_base};
        border-top: 1px solid {p.border};
    }}
    QFrame#TelemetryCard {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 6px;
    }}
    QFrame#MinimapFrame {{
        background-color: {p.bg_canvas};
        border-bottom: 1px solid {p.border};
    }}

    /* Typography */
    QLabel {{
        background: transparent;
        color: {p.text_primary};
    }}
    QLabel#Wordmark {{
        font-size: 15px;
        font-weight: 700;
        letter-spacing: 0.3px;
        color: {p.text_primary};
    }}
    QLabel#SectionHeading {{
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.1px;
        color: {p.text_muted};
        padding-top: 4px;
    }}
    QLabel#MutedLabel {{
        color: {p.text_secondary};
        font-size: 11px;
    }}
    QLabel#MonoLabel {{
        font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
        font-size: 11px;
        color: {p.text_primary};
    }}
    QLabel#MonoMuted {{
        font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
        font-size: 11px;
        color: {p.text_secondary};
    }}
    QLabel#WorldBadge {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 4px;
        padding: 3px 8px;
        font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
        font-size: 11px;
        color: {p.text_secondary};
    }}
    QLabel#DirtyBadge {{
        background-color: transparent;
        border: 1px solid {p.accent};
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: 600;
        color: {p.accent};
    }}

    /* Inputs & Comboboxes (WCAG AA+ contrast in all states) */
    QLineEdit {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 5px;
        padding: 5px 8px;
        selection-background-color: {p.accent};
        selection-color: {p.accent_text};
    }}
    QLineEdit:focus {{
        border: 1px solid {p.accent};
    }}
    QComboBox {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 5px;
        padding: 4px 24px 4px 8px;
        min-height: 22px;
    }}
    QComboBox:hover {{
        background-color: {p.bg_hover};
        border-color: {p.text_muted};
    }}
    QComboBox:focus {{
        border-color: {p.accent};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 22px;
        border-left: 1px solid {p.border_subtle};
        border-top-right-radius: 4px;
        border-bottom-right-radius: 4px;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: none;
        width: 0px;
        height: 0px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border};
        outline: 0;
        padding: 3px;
        selection-background-color: {p.accent};
        selection-color: {p.accent_text};
    }}
    QComboBox QAbstractItemView::item {{
        min-height: 24px;
        padding: 2px 8px;
        border-radius: 3px;
    }}

    /* Buttons & Pills */
    QPushButton, QToolButton {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 5px;
        padding: 5px 10px;
        font-weight: 500;
    }}
    QPushButton:hover, QToolButton:hover {{
        background-color: {p.bg_hover};
        border-color: {p.text_muted};
    }}
    QPushButton:pressed, QToolButton:pressed {{
        background-color: {p.bg_surface};
    }}
    QPushButton:disabled, QToolButton:disabled {{
        color: {p.text_muted};
        background-color: {p.bg_surface};
        border-color: {p.border_subtle};
    }}
    QPushButton:checked, QToolButton:checked {{
        background-color: {p.bg_hover};
        border-color: {p.accent};
        color: {p.accent};
        font-weight: 600;
    }}

    QPushButton#PrimaryButton {{
        background-color: {p.accent};
        color: {p.accent_text};
        border: 1px solid {p.accent};
        font-weight: 700;
        padding: 7px 12px;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: {p.accent_hover};
        border-color: {p.accent_hover};
    }}
    QPushButton#PrimaryButton:pressed {{
        background-color: {p.accent_pressed};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: {p.bg_elevated};
        color: {p.text_muted};
        border-color: {p.border};
    }}

    QPushButton#DangerButton {{
        background-color: {p.danger_bg};
        color: {p.danger_text};
        border: 1px solid {p.danger};
        font-weight: 600;
        padding: 7px 10px;
    }}
    QPushButton#DangerButton:hover {{
        background-color: {p.danger};
        color: #ffffff;
    }}
    QPushButton#DangerButton:disabled {{
        background-color: {p.bg_surface};
        color: {p.text_muted};
        border-color: {p.border_subtle};
    }}

    QPushButton#LandmarkPill {{
        background-color: {p.bg_elevated};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-radius: 11px;
        padding: 2px 9px;
        font-size: 11px;
        font-weight: 500;
    }}
    QPushButton#LandmarkPill:hover {{
        background-color: {p.bg_hover};
        color: {p.text_primary};
        border-color: {p.accent};
    }}
    QPushButton#LandmarkPill:disabled {{
        color: {p.text_muted};
        background-color: transparent;
        border-color: {p.border_subtle};
    }}

    QPushButton#CompactButton, QToolButton#CompactButton {{
        padding: 3px 8px;
        font-size: 11px;
        border-radius: 4px;
    }}

    QPushButton#FilterPill {{
        padding: 2px 7px;
        font-size: 11px;
        border-radius: 4px;
        background-color: transparent;
        border: 1px solid transparent;
        color: {p.text_secondary};
    }}
    QPushButton#FilterPill:hover {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
    }}
    QPushButton#FilterPill:checked {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.accent};
        color: {p.accent};
    }}

    /* Checkboxes (vector indicator drawn cleanly by StudioStyle) */
    QCheckBox {{
        background: transparent;
        color: {p.text_primary};
        spacing: 7px;
        padding: 2px 0px;
    }}
    QCheckBox:disabled {{
        color: {p.text_muted};
    }}
    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
    }}

    /* Timeline Slider */
    QSlider::groove:horizontal {{
        height: 4px;
        background: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{
        background: {p.accent};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {p.accent};
        border: 2px solid {p.bg_base};
        width: 13px;
        height: 13px;
        margin: -6px 0;
        border-radius: 7px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {p.accent_hover};
    }}

    /* Progress Bar */
    QProgressBar {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 3px;
        height: 7px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {p.accent};
        border-radius: 2px;
    }}

    /* Inspector Table */
    QTableWidget {{
        background-color: {p.bg_surface};
        alternate-background-color: {p.bg_base};
        color: {p.text_primary};
        border: none;
        gridline-color: {p.border_subtle};
        selection-background-color: {p.bg_hover};
        selection-color: {p.text_primary};
        outline: 0;
    }}
    QTableWidget::item {{
        padding: 2px 4px;
        border-bottom: 1px solid {p.border_subtle};
    }}
    QHeaderView::section {{
        background-color: {p.bg_elevated};
        color: {p.text_secondary};
        border: none;
        border-bottom: 1px solid {p.border};
        padding: 4px 6px;
        font-size: 11px;
        font-weight: 600;
        text-align: left;
    }}

    /* Scroll Area & Slim Scrollbars */
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.border};
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.text_muted};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        height: 0px;
        background: transparent;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p.border};
        min-width: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {p.text_muted};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        width: 0px;
        background: transparent;
    }}

    /* Splitters */
    QSplitter::handle {{
        background-color: {p.border};
    }}
    QSplitter::handle:horizontal {{
        width: 1px;
    }}
    QSplitter::handle:vertical {{
        height: 2px;
    }}
    QSplitter::handle:hover {{
        background-color: {p.accent};
    }}

    /* Graphics View & Floating Hover HUD */
    QGraphicsView {{
        background-color: {p.bg_canvas};
        border: none;
    }}
    QFrame#HoverHud {{
        background-color: {p.hud_bg};
        border: 1px solid {p.hud_border};
        border-radius: 6px;
    }}
    QToolTip {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border};
        padding: 4px 7px;
        border-radius: 4px;
    }}
    """
