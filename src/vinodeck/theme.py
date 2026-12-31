"""Colour tokens and the global Qt stylesheet for the dark and light themes."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication

from .resources import find_asset


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    sidebar: str
    surface: str
    surface_alt: str
    surface_hi: str
    input: str
    border: str
    border_hi: str
    text: str
    muted: str
    faint: str
    accent: str
    accent_hi: str
    accent_ink: str
    accent_soft: str
    blue: str
    blue_soft: str
    green: str
    green_soft: str
    amber: str
    amber_soft: str
    red: str
    red_soft: str
    violet: str
    violet_soft: str
    pink: str
    pink_soft: str
    muted_soft: str
    shadow: str
    is_dark: bool

    def tone(self, name: str) -> tuple[str, str]:
        """Return (foreground, soft background) for a semantic tone."""
        mapping = {
            "teal": (self.accent, self.accent_soft), "accent": (self.accent, self.accent_soft),
            "blue": (self.blue, self.blue_soft), "green": (self.green, self.green_soft),
            "amber": (self.amber, self.amber_soft), "red": (self.red, self.red_soft),
            "violet": (self.violet, self.violet_soft), "pink": (self.pink, self.pink_soft),
            "muted": (self.muted, self.muted_soft),
        }
        return mapping.get(name, mapping["muted"])

    def qcolor(self, value: str) -> QColor:
        return QColor(value)


DARK = Palette(
    name="dark", bg="#090e13", sidebar="#0b1117", surface="#101820", surface_alt="#141e28",
    surface_hi="#1a2733", input="#0b1219", border="#1b2936", border_hi="#2a3d4f",
    text="#eaf2f7", muted="#91a6b7", faint="#61778a",
    accent="#5eead4", accent_hi="#9af7e7", accent_ink="#03231f", accent_soft="rgba(94, 234, 212, 0.11)",
    blue="#7dd3fc", blue_soft="rgba(125, 211, 252, 0.12)",
    green="#4ade80", green_soft="rgba(74, 222, 128, 0.12)",
    amber="#fbbf24", amber_soft="rgba(251, 191, 36, 0.12)",
    red="#fb7185", red_soft="rgba(251, 113, 133, 0.12)",
    violet="#c4b5fd", violet_soft="rgba(196, 181, 253, 0.12)",
    pink="#f9a8d4", pink_soft="rgba(249, 168, 212, 0.12)",
    muted_soft="rgba(145, 166, 183, 0.12)", shadow="rgba(0, 0, 0, 0.45)", is_dark=True,
)

LIGHT = Palette(
    name="light", bg="#f1f5f6", sidebar="#ffffff", surface="#ffffff", surface_alt="#f6f9fa",
    surface_hi="#eaf1f4", input="#f7fafb", border="#dfe8ed", border_hi="#c3d2dc",
    text="#10232e", muted="#536b7c", faint="#8397a6",
    accent="#0d9488", accent_hi="#0b7f75", accent_ink="#ffffff", accent_soft="rgba(13, 148, 136, 0.10)",
    blue="#0284c7", blue_soft="rgba(2, 132, 199, 0.10)",
    green="#16a34a", green_soft="rgba(22, 163, 74, 0.11)",
    amber="#b45309", amber_soft="rgba(217, 119, 6, 0.12)",
    red="#dc2626", red_soft="rgba(220, 38, 38, 0.10)",
    violet="#6d28d9", violet_soft="rgba(109, 40, 217, 0.10)",
    pink="#be185d", pink_soft="rgba(190, 24, 93, 0.10)",
    muted_soft="rgba(83, 107, 124, 0.10)", shadow="rgba(16, 35, 46, 0.16)", is_dark=False,
)


def _system_is_dark() -> bool:
    try:
        hints = QGuiApplication.styleHints()
        scheme = hints.colorScheme()
        return scheme == 0 or str(scheme).lower().endswith("dark") or "Dark" in str(scheme)
    except Exception:
        return True


def to_qcolor(value: str, alpha: int | None = None) -> QColor:
    """Parse palette colours, including CSS rgba(...) strings, into QColor for custom painting."""
    text = (value or "").strip()
    if text.startswith("rgba(") and text.endswith(")"):
        parts = [p.strip() for p in text[5:-1].split(",")]
        if len(parts) == 4:
            try:
                r, g, b = (int(float(p)) for p in parts[:3])
                a = float(parts[3])
                a_byte = int(round((a * 255) if a <= 1.0 else a))
                if alpha is not None:
                    a_byte = alpha
                return QColor(max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)), max(0, min(255, a_byte)))
            except ValueError:
                pass
    color = QColor(text)
    if alpha is not None and color.isValid():
        color.setAlpha(alpha)
    return color


def resolve_theme(preference: str) -> Palette:
    pref = (preference or "dark").lower()
    if pref == "light":
        return LIGHT
    if pref == "dark":
        return DARK
    if pref == "system":
        return DARK if _system_is_dark() else LIGHT
    return DARK


def load_fonts(app) -> None:
    """Register bundled variable fonts (Inter for UI, JetBrains Mono for logs/code)."""
    for filename in ("fonts/Inter.ttf", "fonts/JetBrainsMono.ttf"):
        path = find_asset(*filename.split("/"))
        if path:
            QFontDatabase.addApplicationFont(str(path))
    font = QFont("Inter")
    font.setPointSize(10)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)


def _combo_arrow(p: Palette) -> str:
    """Write the combo-box chevron to the cache dir and return its path for use in QSS url()."""
    try:
        from . import icons
        from .config import cache_dir

        folder = cache_dir() / "qss"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"chevron-down-{p.name}.svg"
        content = icons.svg_document("chevron-down", p.muted, 24, 2.2)
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            target.write_text(content, encoding="utf-8")
        return target.as_posix()
    except Exception:
        return ""


def build_qss(p: Palette) -> str:
    arrow = _combo_arrow(p)
    arrow_rule = f'image: url("{arrow}"); width: 12px; height: 12px;' if arrow else ""
    return f"""
* {{ outline: 0; }}
QWidget {{ color: {p.text}; font-family: "Inter", "Noto Sans", "DejaVu Sans", sans-serif; font-size: 13px; }}
QMainWindow, QWidget#appRoot, QDialog {{ background: {p.bg}; }}
QWidget#page, QWidget#transparent, QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QFrame#sidebar {{ background: {p.sidebar}; border-right: 1px solid {p.border}; }}
QFrame[card="true"] {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 16px; }}
QFrame[softCard="true"] {{ background: {p.surface_alt}; border: 1px solid {p.border}; border-radius: 12px; }}
QFrame[inset="true"] {{ background: {p.input}; border: 1px solid {p.border}; border-radius: 12px; }}
QFrame[segmented="true"] {{ background: {p.input}; border: 1px solid {p.border}; border-radius: 11px; }}
QFrame[divider="true"] {{ background: {p.border}; border: none; min-height: 1px; max-height: 1px; }}

QLabel {{ background: transparent; }}
QLabel#pageTitle {{ font-size: 26px; font-weight: 700; color: {p.text}; }}
QLabel#pageSubtitle {{ font-size: 13px; color: {p.muted}; }}
QLabel#cardTitle {{ font-size: 15px; font-weight: 600; color: {p.text}; }}
QLabel#brandTitle {{ font-size: 17px; font-weight: 700; color: {p.text}; }}
QLabel#brandSub {{ font-size: 10px; font-weight: 600; color: {p.faint}; }}
QLabel#muted {{ color: {p.muted}; }}
QLabel#faint {{ color: {p.faint}; }}
QLabel#fieldLabel {{ font-size: 12px; font-weight: 600; color: {p.muted}; }}
QLabel#mono {{ font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; color: {p.text}; }}
QLabel#endpointUrl {{ font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; color: {p.accent}; }}
QLabel#bigMetric {{ font-size: 24px; font-weight: 700; color: {p.text}; }}
QLabel#emptyTitle {{ font-size: 16px; font-weight: 600; color: {p.text}; }}
QLabel#emptyText {{ font-size: 13px; color: {p.muted}; }}
QLabel#kpiValue {{ font-size: 22px; font-weight: 700; color: {p.text}; }}
QLabel#kpiLabel {{ font-size: 11px; font-weight: 600; color: {p.faint}; }}
QLabel#sectionLabel {{ font-size: 11px; font-weight: 700; color: {p.faint}; }}
QLabel#errorText {{ color: {p.red}; }}
QLabel#goodText {{ color: {p.green}; }}
QLabel#warnText {{ color: {p.amber}; }}
QLabel#chatUser {{ background: {p.accent_soft}; color: {p.text}; border: 1px solid {p.accent_soft}; border-radius: 14px; padding: 10px 14px; }}
QLabel#chatAssistant {{ background: {p.surface_alt}; color: {p.text}; border: 1px solid {p.border}; border-radius: 14px; padding: 11px 14px; }}
QLabel#chatError {{ background: {p.red_soft}; color: {p.red}; border: 1px solid {p.red_soft}; border-radius: 12px; padding: 10px 14px; }}
QLabel#chatReasoning {{ background: transparent; color: {p.faint}; padding: 0 2px; font-size: 12px; }}

QLabel[tone="teal"] {{ background: {p.accent_soft}; color: {p.accent}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="blue"] {{ background: {p.blue_soft}; color: {p.blue}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="green"] {{ background: {p.green_soft}; color: {p.green}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="amber"] {{ background: {p.amber_soft}; color: {p.amber}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="red"] {{ background: {p.red_soft}; color: {p.red}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="violet"] {{ background: {p.violet_soft}; color: {p.violet}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="pink"] {{ background: {p.pink_soft}; color: {p.pink}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}
QLabel[tone="muted"] {{ background: {p.muted_soft}; color: {p.muted}; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600; }}

QPushButton {{ border: 1px solid transparent; background: transparent; color: {p.text}; padding: 8px 13px; border-radius: 9px; font-weight: 500; }}
QPushButton:hover {{ background: {p.surface_hi}; }}
QPushButton:pressed {{ background: {p.border}; }}
QPushButton[kind="primary"] {{ background: {p.accent}; color: {p.accent_ink}; font-weight: 700; padding: 9px 16px; }}
QPushButton[kind="primary"]:hover {{ background: {p.accent_hi}; }}
QPushButton[kind="primary"]:pressed {{ background: {p.accent}; }}
QPushButton[kind="primary"]:disabled {{ background: {p.surface_hi}; color: {p.faint}; }}
QPushButton[kind="secondary"] {{ background: {p.surface_alt}; border: 1px solid {p.border_hi}; color: {p.text}; padding: 9px 14px; }}
QPushButton[kind="secondary"]:hover {{ background: {p.surface_hi}; border-color: {p.faint}; }}
QPushButton[kind="secondary"]:disabled {{ background: {p.surface}; border-color: {p.border}; color: {p.faint}; }}
QPushButton[kind="ghost"] {{ color: {p.muted}; padding: 7px 10px; }}
QPushButton[kind="ghost"]:hover {{ color: {p.text}; background: {p.surface_hi}; }}
QPushButton[kind="ghost"]:disabled {{ color: {p.faint}; }}
QPushButton[kind="danger"] {{ background: {p.red_soft}; color: {p.red}; border: 1px solid transparent; padding: 9px 14px; font-weight: 600; }}
QPushButton[kind="danger"]:hover {{ border-color: {p.red}; background: {p.red_soft}; }}
QPushButton[kind="danger"]:disabled {{ background: {p.surface}; color: {p.faint}; }}
QPushButton[kind="stop"] {{ background: {p.red_soft}; color: {p.red}; border: 1px solid transparent; font-weight: 700; padding: 9px 16px; }}
QPushButton[kind="stop"]:hover {{ border-color: {p.red}; }}
QPushButton[kind="stop"]:disabled {{ background: {p.surface_hi}; color: {p.faint}; }}
QPushButton[kind="link"] {{ color: {p.accent}; padding: 2px 0; font-weight: 600; }}
QPushButton[kind="link"]:hover {{ background: transparent; color: {p.accent_hi}; }}
QPushButton[kind="sheet"] {{ background: {p.surface_alt}; border: 1px solid {p.border}; color: {p.text}; }}
QPushButton[kind="sheet"]:checked {{ background: {p.accent_soft}; border-color: {p.accent}; color: {p.accent}; font-weight: 600; }}
QPushButton[kind="toggle"] {{ background: {p.surface_alt}; border: 1px solid {p.border}; color: {p.muted}; border-radius: 16px; padding: 6px 14px; font-size: 12px; font-weight: 600; }}
QPushButton[kind="toggle"]:hover {{ color: {p.text}; border-color: {p.border_hi}; }}
QPushButton[kind="toggle"]:checked {{ background: {p.accent_soft}; border-color: {p.accent}; color: {p.accent}; }}
QPushButton[iconButton="true"] {{ padding: 0; min-width: 34px; max-width: 34px; min-height: 34px; max-height: 34px; border-radius: 9px; background: transparent; }}
QPushButton[iconButton="true"]:hover {{ background: {p.surface_hi}; }}
QPushButton[iconButton="true"]:disabled {{ background: transparent; }}
QPushButton[nav="true"] {{ text-align: left; padding: 10px 12px; border-radius: 10px; color: {p.muted}; font-weight: 500; }}
QPushButton[nav="true"]:hover {{ background: {p.surface_hi}; color: {p.text}; }}
QPushButton[nav="true"]:checked {{ background: {p.accent_soft}; color: {p.accent}; font-weight: 700; }}
QPushButton[seg="true"] {{ background: transparent; color: {p.muted}; padding: 7px 12px; border-radius: 8px; font-weight: 500; }}
QPushButton[seg="true"]:hover {{ color: {p.text}; }}
QPushButton[seg="true"]:checked {{ background: {p.surface_hi}; color: {p.text}; font-weight: 600; }}
QPushButton[counterpill="true"] {{ background: transparent; border: 1px solid {p.border}; color: {p.muted}; border-radius: 15px; padding: 6px 13px; font-size: 12px; font-weight: 500; }}
QPushButton[counterpill="true"]:hover {{ color: {p.text}; border-color: {p.border_hi}; }}
QPushButton[counterpill="true"]:checked {{ background: {p.accent_soft}; border-color: {p.accent}; color: {p.accent}; font-weight: 600; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p.input}; border: 1px solid {p.border}; border-radius: 9px; padding: 8px 11px; color: {p.text};
    selection-background-color: {p.accent}; selection-color: {p.accent_ink};
}}
QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {p.border_hi}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {p.accent}; }}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{ color: {p.faint}; background: {p.surface}; }}
QLineEdit#searchInput {{ padding: 9px 12px; }}
QLineEdit#pathInput {{ font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; }}
QLineEdit#aliasInput {{ font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; }}
QComboBox::drop-down {{ border: none; width: 28px; background: transparent; }}
QComboBox::down-arrow {{ {arrow_rule} }}
QComboBox QAbstractItemView {{ background: {p.surface_alt}; border: 1px solid {p.border_hi}; padding: 4px; selection-background-color: {p.accent_soft}; selection-color: {p.text}; outline: 0; }}
QComboBox QAbstractItemView::item {{ min-height: 30px; padding: 2px 8px; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0px; border: none; background: transparent; }}
QPlainTextEdit#chatInput {{ background: {p.surface_alt}; border: 1px solid {p.border}; border-radius: 13px; padding: 10px 12px; }}
QPlainTextEdit#chatInput:focus {{ border: 1px solid {p.accent}; }}
QTextEdit#consoleView, QPlainTextEdit#consoleView {{ background: transparent; border: none; padding: 2px; font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; }}
QPlainTextEdit#codeBlock {{ background: {p.input}; border: 1px solid {p.border}; font-family: "JetBrains Mono", monospace; font-size: 12px; }}

QTableView {{ background: transparent; border: none; gridline-color: transparent; outline: 0; selection-background-color: transparent; }}
QTableView::item {{ border: none; padding: 0; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {p.faint}; border: none; border-bottom: 1px solid {p.border}; padding: 8px 10px; font-size: 11px; font-weight: 700; }}
QTableCornerButton::section {{ background: transparent; border: none; }}

QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p.border_hi}; min-height: 28px; border-radius: 4px; }}
QScrollBar::handle:vertical:hover {{ background: {p.faint}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; background: transparent; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p.border_hi}; min-width: 28px; border-radius: 4px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; background: transparent; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}

QProgressBar {{ background: {p.surface_hi}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 4px; background: {p.surface_hi}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p.accent}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {p.accent_hi}; }}

QToolTip {{ background: {p.surface_hi}; color: {p.text}; border: 1px solid {p.border_hi}; padding: 6px 8px; border-radius: 6px; }}
QMenu {{ background: {p.surface_alt}; border: 1px solid {p.border_hi}; padding: 5px; }}
QMenu::item {{ padding: 6px 18px 6px 10px; border-radius: 6px; }}
QMenu::item:selected {{ background: {p.accent_soft}; color: {p.accent}; }}
QFrame#consolePanel {{ background: {p.surface}; border-top: 1px solid {p.border}; }}
QFrame#topbar {{ background: {p.bg}; border: none; }}
QFrame#scrollArea {{ background: transparent; border: none; }}
QFrame#detailPanel {{ background: {p.surface_alt}; border: 1px solid {p.border}; border-radius: 14px; }}
QFrame#rowCard {{ background: {p.surface_alt}; border: 1px solid {p.border}; border-radius: 12px; }}
QFrame#rowCard:hover {{ border-color: {p.border_hi}; }}
QFrame#rowCard[selected="true"] {{ border-color: {p.accent}; background: {p.accent_soft}; }}
QFrame#kpiCard {{ background: {p.surface_alt}; border: 1px solid {p.border}; border-radius: 12px; }}
QFrame#brandTile {{ background: {p.accent_soft}; border: 1px solid {p.accent_soft}; border-radius: 11px; }}
QLabel#toast {{ background: {p.surface_hi}; color: {p.text}; border: 1px solid {p.border_hi}; border-radius: 13px; padding: 11px 18px; font-weight: 600; }}
"""
