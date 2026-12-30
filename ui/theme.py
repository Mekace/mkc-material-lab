"""MKC Brand Identity & Emil Kowalski Design-Engineering Theme System.

Palette:
- Space Black (#08090D): primary architectural dark canvas & surfaces
- Burnt Orange (#EA580C): high-contrast technical accent
- Mellow White (#F1EDE6): warm, crisp primary typography

Typography:
- Display / Headings: Chakra Petch
- Body / UI: Plus Jakarta Sans
- Technical Data / Params: JetBrains Mono / Fira Code
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
LOGO_PATH = ASSETS_DIR / "mkc_logo.png"


# MKC Space Black + Burnt Orange + Mellow White Token System
COLORS = {
    "bg_void": "#08090D",         # MKC Space Black (deepest canvas & chrome)
    "bg_window": "#0B0D13",       # Primary window frame
    "bg_panel": "#10131B",        # Elevated side panels
    "bg_surface": "#161A25",      # Cards & interactive controls
    "bg_input": "#0A0C11",        # Recessed input & slider groove
    "bg_hover": "#1E2332",        # Crisp hover lift
    "bg_selected": "#24150D",     # Warm Burnt Orange-tinted active row
    "border_subtle": "#1E2230",   # Hairline architectural divider
    "border_strong": "#2E354A",   # Emphasized technical frame border
    "grid_minor": "#10131C",      # Space Black blueprint minor grid
    "grid_major": "#191E2D",      # Space Black blueprint major grid
    "accent": "#EA580C",          # MKC Burnt Orange primary accent
    "accent_hover": "#F97316",    # Crisp orange hover highlight
    "accent_pressed": "#C2410C",  # Tactile active press orange
    "accent_dim": "#33170A",      # Translucent-feel burnt orange fill
    "accent_amber": "#FB923C",    # Secondary warm orange indicator
    "status_ok": "#22C55E",       # Clean status green
    "danger": "#EF4444",          # Delete / destructive red
    "danger_hover": "#F87171",
    "text_primary": "#F1EDE6",    # MKC Mellow White primary ink
    "text_secondary": "#A5A097",  # Warm muted technical slate
    "text_muted": "#6B6862",      # Disabled / subtle captions
}


HEADING_FONT_CANDIDATES = ("Chakra Petch", "Montserrat", "Noto Sans", "DejaVu Sans")
MONO_FONT_CANDIDATES = ("JetBrains Mono", "Fira Code", "DejaVu Sans Mono", "Monospace")
UI_FONT_CANDIDATES = ("Plus Jakarta Sans", "Noto Sans", "DejaVu Sans")


class _EmilCraftProxyStyle(QProxyStyle):
    """Applies Emil Kowalski's interaction micro-details to Qt's Fusion style.

    - Tooltips wait 360ms initially to avoid accidental flicker, then stay
      "warm" for 1400ms so hovering across adjacent toolbar controls opens
      subsequent tooltips instantaneously without sluggish delay.
    """

    def styleHint(self, hint, option=None, widget=None, returnData=None):  # type: ignore[override]
        if hint == QStyle.StyleHint.SH_ToolTip_WakeUpDelay:
            return 360
        if hint == QStyle.StyleHint.SH_ToolTip_FallAsleepDelay:
            return 1400
        return super().styleHint(hint, option, widget, returnData)


def _pick_font_family(candidates: tuple[str, ...], fallback: str) -> str:
    available = set(QFontDatabase.families())
    for family in candidates:
        if family in available:
            return family
    return fallback


def heading_font(size: int = 10, bold: bool = True) -> QFont:
    family = _pick_font_family(HEADING_FONT_CANDIDATES, "Sans Serif")
    font = QFont(family, size)
    font.setWeight(QFont.Weight.Bold if bold else QFont.Weight.DemiBold)
    font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 105.0)
    return font


def mono_font(size: int = 9, bold: bool = False) -> QFont:
    family = _pick_font_family(MONO_FONT_CANDIDATES, "Monospace")
    font = QFont(family, size)
    font.setStyleHint(QFont.StyleHint.Monospace)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    return font


def ui_font(size: int = 9) -> QFont:
    family = _pick_font_family(UI_FONT_CANDIDATES, "Sans Serif")
    return QFont(family, size)


def mkc_logo_pixmap(height: int = 20) -> QPixmap:
    """Load the crisp transparent MKC Burnt Orange M-mark scaled smoothly to height."""
    if not LOGO_PATH.is_file():
        return QPixmap()
    pix = QPixmap(str(LOGO_PATH))
    if pix.isNull():
        return pix
    return pix.scaledToHeight(height, Qt.TransformationMode.SmoothTransformation)


def mkc_app_icon() -> QIcon:
    """Build a crisp application icon from the MKC logo mark on Space Black."""
    if not LOGO_PATH.is_file():
        return QIcon()
    raw = QPixmap(str(LOGO_PATH))
    if raw.isNull():
        return QIcon()

    size = 128
    canvas = QPixmap(size, size)
    canvas.fill(Qt.GlobalColor.transparent)
    p = QPainter(canvas)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    p.setBrush(QColor(COLORS["bg_void"]))
    p.setPen(QPen(QColor(COLORS["border_strong"]), 3.0))
    p.drawRoundedRect(4, 4, size - 8, size - 8, 22, 22)

    logo_scaled = raw.scaled(
        92,
        92,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    lx = (size - logo_scaled.width()) // 2
    ly = (size - logo_scaled.height()) // 2
    p.drawPixmap(lx, ly, logo_scaled)
    p.end()
    return QIcon(canvas)


def build_stylesheet() -> str:
    """Build the MKC Space Black / Burnt Orange / Mellow White QSS stylesheet."""
    heading_stack = '"Chakra Petch", "Montserrat", "Noto Sans", "DejaVu Sans", sans-serif'
    mono_stack = '"JetBrains Mono", "Fira Code", "DejaVu Sans Mono", monospace'
    ui_stack = '"Plus Jakarta Sans", "Noto Sans", "DejaVu Sans", sans-serif'
    c = COLORS

    return f"""
    QWidget {{
        background-color: {c["bg_window"]};
        color: {c["text_primary"]};
        font-family: {ui_stack};
        font-size: 12px;
        selection-background-color: {c["accent_dim"]};
        selection-color: {c["text_primary"]};
    }}

    QMainWindow {{
        background-color: {c["bg_window"]};
    }}

    QMainWindow::separator {{
        background-color: {c["border_subtle"]};
        width: 1px;
        height: 1px;
    }}

    QSplitter::handle {{
        background-color: {c["border_subtle"]};
    }}
    QSplitter::handle:horizontal {{
        width: 2px;
    }}
    QSplitter::handle:hover {{
        background-color: {c["accent"]};
    }}

    /* Menu Bar & Menus */
    QMenuBar {{
        background-color: {c["bg_void"]};
        color: {c["text_secondary"]};
        border-bottom: 1px solid {c["border_subtle"]};
        padding: 2px 8px;
        font-family: {heading_stack};
        font-size: 11px;
        font-weight: 600;
    }}
    QMenuBar::item {{
        background: transparent;
        padding: 5px 10px;
        border-radius: 3px;
    }}
    QMenuBar::item:selected {{
        background-color: {c["bg_hover"]};
        color: {c["text_primary"]};
    }}
    QMenu {{
        background-color: {c["bg_panel"]};
        border: 1px solid {c["border_strong"]};
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 24px 6px 12px;
        border-radius: 3px;
    }}
    QMenu::item:selected {{
        background-color: {c["bg_selected"]};
        color: {c["accent_hover"]};
    }}
    QMenu::separator {{
        height: 1px;
        background-color: {c["border_subtle"]};
        margin: 4px 6px;
    }}

    /* Status Bar */
    QStatusBar {{
        background-color: {c["bg_void"]};
        color: {c["text_secondary"]};
        border-top: 1px solid {c["border_subtle"]};
        font-family: {mono_stack};
        font-size: 11px;
        min-height: 24px;
    }}
    QStatusBar::item {{
        border: none;
    }}

    /* Panel Containers & Hairline Cards */
    QFrame[panel="true"] {{
        background-color: {c["bg_panel"]};
    }}
    QFrame[card="true"] {{
        background-color: {c["bg_surface"]};
        border: 1px solid {c["border_subtle"]};
        border-radius: 5px;
    }}
    QFrame[divider="true"] {{
        background-color: {c["border_subtle"]};
        max-height: 1px;
        min-height: 1px;
    }}

    QLabel[role="brand"] {{
        font-family: {heading_stack};
        font-size: 13px;
        font-weight: 700;
        color: {c["text_primary"]};
        letter-spacing: 1.2px;
        background: transparent;
    }}
    QLabel[role="panel-title"] {{
        font-family: {heading_stack};
        font-size: 11px;
        font-weight: 700;
        color: {c["accent_hover"]};
        letter-spacing: 1.3px;
        background: transparent;
    }}
    QLabel[role="section-title"] {{
        font-family: {heading_stack};
        font-size: 10px;
        font-weight: 700;
        color: {c["text_secondary"]};
        letter-spacing: 1.1px;
        background: transparent;
    }}
    QLabel[role="mono"] {{
        font-family: {mono_stack};
        font-size: 11px;
        color: {c["text_primary"]};
        background: transparent;
    }}
    QLabel[role="mono-muted"] {{
        font-family: {mono_stack};
        font-size: 10px;
        color: {c["text_secondary"]};
        background: transparent;
    }}
    QLabel[role="badge"] {{
        font-family: {mono_stack};
        font-size: 10px;
        font-weight: 600;
        color: {c["accent_hover"]};
        background-color: {c["bg_input"]};
        border: 1px solid {c["border_strong"]};
        border-radius: 4px;
        padding: 2px 7px;
    }}

    /* Tactile Buttons (Emil Kowalski press-response craft) */
    QPushButton {{
        background-color: {c["bg_surface"]};
        color: {c["text_primary"]};
        border: 1px solid {c["border_strong"]};
        border-radius: 4px;
        padding: 5px 10px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {c["bg_hover"]};
        border-color: {c["accent"]};
    }}
    QPushButton:pressed {{
        background-color: {c["bg_selected"]};
        border-color: {c["accent_pressed"]};
        padding-top: 6px;
        padding-bottom: 4px;
    }}
    QPushButton:disabled {{
        color: {c["text_muted"]};
        border-color: {c["border_subtle"]};
        background-color: {c["bg_input"]};
    }}
    QPushButton[variant="primary"] {{
        background-color: {c["accent"]};
        border: 1px solid {c["accent_hover"]};
        color: {c["text_primary"]};
        font-family: {heading_stack};
        font-weight: 700;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {c["accent_hover"]};
        border-color: #FDBA74;
    }}
    QPushButton[variant="primary"]:pressed {{
        background-color: {c["accent_pressed"]};
        border-color: {c["accent"]};
        padding-top: 6px;
        padding-bottom: 4px;
    }}
    QPushButton[variant="danger"] {{
        background-color: #261216;
        border: 1px solid #6E1D24;
        color: #FCA5A5;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: #3D1920;
        border-color: {c["danger"]};
        color: {c["text_primary"]};
    }}
    QPushButton[variant="danger"]:pressed {{
        background-color: #521D27;
        padding-top: 6px;
        padding-bottom: 4px;
    }}
    QPushButton[variant="tool"] {{
        padding: 4px 8px;
        font-family: {mono_stack};
        font-size: 11px;
    }}
    QPushButton[variant="tool"]:pressed {{
        padding-top: 5px;
        padding-bottom: 3px;
    }}
    QPushButton[variant="tool"]:checked {{
        background-color: {c["accent_dim"]};
        border-color: {c["accent"]};
        color: {c["text_primary"]};
    }}
    QPushButton[variant="mode"] {{
        background-color: {c["bg_input"]};
        border: 1px solid {c["border_subtle"]};
        color: {c["text_secondary"]};
        padding: 5px 12px;
        font-family: {heading_stack};
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton[variant="mode"]:hover {{
        color: {c["text_primary"]};
        border-color: {c["border_strong"]};
    }}
    QPushButton[variant="mode"]:pressed {{
        padding-top: 6px;
        padding-bottom: 4px;
    }}
    QPushButton[variant="mode"]:checked {{
        background-color: {c["accent_dim"]};
        border-color: {c["accent"]};
        color: {c["text_primary"]};
    }}
    QPushButton[variant="pill"] {{
        background-color: {c["bg_input"]};
        border: 1px solid {c["border_subtle"]};
        color: {c["text_secondary"]};
        padding: 3px 9px;
        border-radius: 3px;
        font-family: {mono_stack};
        font-size: 10px;
        font-weight: 600;
    }}
    QPushButton[variant="pill"]:hover {{
        color: {c["text_primary"]};
        border-color: {c["border_strong"]};
    }}
    QPushButton[variant="pill"]:checked {{
        background-color: {c["accent_dim"]};
        border-color: {c["accent"]};
        color: {c["accent_hover"]};
    }}

    /* Precision Inputs */
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {c["bg_input"]};
        color: {c["text_primary"]};
        border: 1px solid {c["border_subtle"]};
        border-radius: 4px;
        padding: 4px 7px;
        font-family: {mono_stack};
        font-size: 11px;
        min-height: 20px;
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {c["border_strong"]};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {c["accent"]};
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        background-color: {c["bg_surface"]};
        border-left: 1px solid {c["border_subtle"]};
        width: 16px;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {c["bg_hover"]};
        border-left-color: {c["accent"]};
    }}
    QComboBox::drop-down {{
        background-color: {c["bg_surface"]};
        border-left: 1px solid {c["border_subtle"]};
        width: 20px;
    }}
    QComboBox::drop-down:hover {{
        background-color: {c["bg_hover"]};
    }}
    QComboBox QAbstractItemView {{
        background-color: {c["bg_panel"]};
        border: 1px solid {c["border_strong"]};
        selection-background-color: {c["bg_selected"]};
        selection-color: {c["accent_hover"]};
        outline: 0;
    }}

    /* Burnt Orange Precision Sliders */
    QSlider::groove:horizontal {{
        height: 4px;
        background: {c["bg_input"]};
        border: 1px solid {c["border_subtle"]};
        border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{
        background: {c["accent"]};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {c["text_primary"]};
        border: 2px solid {c["accent"]};
        width: 11px;
        height: 11px;
        margin: -5px 0;
        border-radius: 2px;
    }}
    QSlider::handle:horizontal:hover {{
        background: #FFF7ED;
        border-color: {c["accent_hover"]};
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 8px;
        background: transparent;
        color: {c["text_primary"]};
    }}
    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 3px;
        border: 1px solid {c["border_strong"]};
        background-color: {c["bg_input"]};
    }}
    QCheckBox::indicator:hover {{
        border-color: {c["accent"]};
    }}
    QCheckBox::indicator:checked {{
        background-color: {c["accent"]};
        border-color: {c["accent_hover"]};
    }}

    /* Layer Stack List */
    QListWidget {{
        background-color: {c["bg_input"]};
        border: 1px solid {c["border_subtle"]};
        border-radius: 5px;
        padding: 4px;
        outline: 0;
    }}
    QListWidget::item {{
        background-color: {c["bg_surface"]};
        border: 1px solid {c["border_subtle"]};
        border-radius: 4px;
        margin: 2px 0px;
        padding: 0px;
    }}
    QListWidget::item:hover {{
        background-color: {c["bg_hover"]};
        border-color: {c["border_strong"]};
    }}
    QListWidget::item:selected {{
        background-color: {c["bg_selected"]};
        border: 1px solid {c["accent"]};
    }}

    /* Scroll Areas & Minimal Scrollbars */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: {c["bg_void"]};
        width: 8px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background: {c["border_strong"]};
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {c["accent"]};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: {c["bg_void"]};
        height: 8px;
        margin: 0;
    }}
    QScrollBar::handle:horizontal {{
        background: {c["border_strong"]};
        min-width: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {c["accent"]};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}

    QToolTip {{
        background-color: {c["bg_void"]};
        color: {c["text_primary"]};
        border: 1px solid {c["accent"]};
        padding: 5px 9px;
        font-family: {mono_stack};
        font-size: 11px;
    }}
    """


def apply_blueprint_theme(app: QApplication) -> None:
    """Apply MKC Space Black / Burnt Orange / Mellow White theme & Emil craft style."""
    app.setStyle(_EmilCraftProxyStyle("Fusion"))
    app.setFont(ui_font(9))
    icon = mkc_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg_window"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["bg_input"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["bg_panel"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["bg_surface"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent_dim"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Link, QColor(COLORS["accent_hover"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS["text_muted"]))
    app.setPalette(palette)

    app.setStyleSheet(build_stylesheet())


def draw_blueprint_grid(
    painter: QPainter,
    rect: QRectF,
    origin: QPointF,
    minor_step: float = 24.0,
    major_every: int = 5,
) -> None:
    """Paint the MKC Space Black architectural technical grid onto a QPainter canvas."""
    painter.fillRect(rect, QColor(COLORS["bg_void"]))

    if minor_step < 6.0:
        minor_step = 6.0
    major_step = minor_step * major_every

    left = rect.left()
    right = rect.right()
    top = rect.top()
    bottom = rect.bottom()

    minor_pen = QPen(QColor(COLORS["grid_minor"]), 1.0)
    major_pen = QPen(QColor(COLORS["grid_major"]), 1.0)

    painter.setPen(minor_pen)
    start_x = origin.x() + ((left - origin.x()) // minor_step) * minor_step
    x = start_x
    while x <= right:
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        x += minor_step

    start_y = origin.y() + ((top - origin.y()) // minor_step) * minor_step
    y = start_y
    while y <= bottom:
        painter.drawLine(QPointF(left, y), QPointF(right, y))
        y += minor_step

    painter.setPen(major_pen)
    start_mx = origin.x() + ((left - origin.x()) // major_step) * major_step
    mx = start_mx
    while mx <= right:
        painter.drawLine(QPointF(mx, top), QPointF(mx, bottom))
        mx += major_step

    start_my = origin.y() + ((top - origin.y()) // major_step) * major_step
    my = start_my
    while my <= bottom:
        painter.drawLine(QPointF(left, my), QPointF(right, my))
        my += major_step
