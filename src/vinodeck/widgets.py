"""Reusable widgets that give VinoDeck its look: cards, pills, toggles, icon buttons, dialogs."""
from __future__ import annotations

from typing import Callable, Iterable

from PySide6.QtCore import (QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen)
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QDialog, QFrame, QGraphicsOpacityEffect,
                               QGridLayout, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from . import icons
from .capabilities import capability_badges
from .i18n import tr
from .theme import DARK, Palette, to_qcolor


def repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def make_label(text: str = "", object_name: str | None = None, *, wrap: bool = False,
               tone: str | None = None, selectable: bool = False, align=None) -> QLabel:
    label = QLabel(text)
    if object_name:
        label.setObjectName(object_name)
    label.setWordWrap(wrap)
    if tone:
        label.setProperty("tone", tone)
    if selectable:
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if align is not None:
        label.setAlignment(align)
    return label


class Badge(QLabel):
    """Small rounded label with a semantic tone. ``wrap=True`` turns it into a full-width bar."""

    def __init__(self, text: str = "", tone: str = "muted", parent: QWidget | None = None, *, wrap: bool = False):
        super().__init__(text, parent)
        self.setProperty("tone", tone)
        if wrap:
            self.setWordWrap(True)
            self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        else:
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set(self, text: str, tone: str | None = None) -> None:
        self.setText(text)
        if tone is not None:
            self.setProperty("tone", tone)
            repolish(self)
        self.setVisible(bool(text))


def set_badge(label: QLabel, text: str, tone: str | None = None) -> None:
    label.setText(text)
    if tone is not None and label.property("tone") != tone:
        label.setProperty("tone", tone)
        repolish(label)


class FlowLayout(QLayout):
    """Layout that lays items out left to right and wraps them onto new lines."""

    def __init__(self, parent: QWidget | None = None, h_spacing: int = 6, v_spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._h_spacing = h_spacing
        self._v_spacing = v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y, line_height = area.x(), area.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_spacing
            if next_x - self._h_spacing > area.right() + 1 and line_height > 0:
                x = area.x()
                y += line_height + self._v_spacing
                next_x = x + hint.width() + self._h_spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()


def badge_flow(badges: Iterable[tuple[str, str, str]]) -> QWidget:
    """A wrapping row of Badge widgets from (label, tone, tooltip) tuples."""
    holder = QWidget()
    holder.setObjectName("transparent")
    flow = FlowLayout(holder)
    for label, tone, tip in badges:
        badge = Badge(label, tone)
        if tip:
            badge.setToolTip(tip)
        flow.addWidget(badge)
    holder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    return holder


def capability_badges_widget(caps, *, include_context: bool = True) -> QWidget:
    """Wrapping row(s) of Badge widgets describing a model's capabilities."""
    return badge_flow(capability_badges(caps, include_context=include_context))


_ICON_COLOR_ATTR = {
    "primary": "accent_ink", "danger": "red", "stop": "red", "ghost": "muted", "link": "accent",
    "toggle": "muted",
}


class AppButton(QPushButton):
    """Push button whose SVG icon is tinted according to its kind and the active theme."""

    def __init__(self, text: str = "", kind: str = "secondary", icon_name: str | None = None,
                 slot: Callable | None = None, *, checkable: bool = False, icon_size: int = 16,
                 parent: QWidget | None = None, tooltip: str = ""):
        super().__init__(text, parent)
        self._kind = kind
        self._icon_name = icon_name
        self._icon_size = icon_size
        self._palette = DARK
        self.setProperty("kind", kind)
        self.setCheckable(checkable)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)
        if slot is not None:
            # QPushButton.clicked carries a `checked` bool; never let it shift the slot's own default arguments.
            self.clicked.connect(lambda _checked=False, _slot=slot: _slot())
        self._refresh_icon()

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        if not self._icon_name:
            return
        p = self._palette
        if self._kind == "toggle":
            color = p.accent if self.isChecked() else p.muted
        elif self._kind == "sheet":
            color = p.accent if self.isChecked() else p.text
        else:
            color = getattr(p, _ICON_COLOR_ATTR.get(self._kind, "text"))
        self.setIcon(icons.icon(self._icon_name, color, self._icon_size))
        self.setIconSize(QSize(self._icon_size, self._icon_size))

    def set_kind(self, kind: str, text: str | None = None, icon_name: str | None = None) -> None:
        self._kind = kind
        self._icon_name = icon_name
        if text is not None:
            self.setText(text)
        self.setProperty("kind", kind)
        repolish(self)
        self._refresh_icon()

    def set_checked_silent(self, checked: bool) -> None:
        self.blockSignals(True)
        self.setChecked(checked)
        self.blockSignals(False)
        self._refresh_icon()

    def setChecked(self, checked: bool) -> None:  # noqa: N802 (Qt naming)
        super().setChecked(checked)
        if getattr(self, "_kind", "") in ("toggle", "sheet"):
            self._refresh_icon()


class IconButton(QPushButton):
    """Square icon-only button: IconButton(tooltip, icon_name, slot=None, ...)."""

    def __init__(self, tooltip: str, icon_name: str, slot: Callable | None = None,
                 parent: QWidget | None = None, size: int = 34, icon_size: int = 17):
        super().__init__(parent)
        self._icon_name = icon_name
        self._icon_size = icon_size
        self._palette = DARK
        self.setProperty("iconButton", True)
        self.setFixedSize(size, size)
        self.setIconSize(QSize(icon_size, icon_size))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)
        if slot is not None:
            self.clicked.connect(lambda _checked=False, _slot=slot: _slot())
        self._refresh_icon()

    def set_icon(self, name: str) -> None:
        self._icon_name = name
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        self.setIcon(icons.icon(self._icon_name, self._palette.muted, self._icon_size))

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self._refresh_icon()


class NavButton(QPushButton):
    def __init__(self, text: str, icon_name: str, parent: QWidget | None = None):
        super().__init__(text, parent)
        self._icon_name = icon_name
        self._palette = DARK
        self.setProperty("nav", True)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)
        self.setIconSize(QSize(18, 18))
        self.toggled.connect(lambda _checked: self._refresh_icon())
        self._refresh_icon()

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        color = self._palette.accent if self.isChecked() else self._palette.muted
        self.setIcon(icons.icon(self._icon_name, color, 18))


class LogoWidget(QWidget):
    """The VinoDeck mark: a gradient tile with three stacked decks."""

    def __init__(self, size: int = 40, parent: QWidget | None = None):
        super().__init__(parent)
        self._size = size
        self._palette = DARK
        self.setFixedSize(size, size)

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = float(self._size)
        rect = QRectF(0, 0, s, s)
        radius = s * 0.28
        gradient = QLinearGradient(0, 0, s, s)
        gradient.setColorAt(0.0, QColor("#8ef5e5"))
        gradient.setColorAt(0.55, QColor(self._palette.accent))
        gradient.setColorAt(1.0, QColor("#38bdf8"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(gradient))
        painter.drawRoundedRect(rect, radius, radius)
        ink = QColor("#052622")
        painter.setBrush(ink)
        unit = s / 40.0
        for x, y, w, h, alpha in ((8, 8, 24, 6.2, 255), (8, 16.8, 17.5, 6.2, 230), (8, 25.6, 11, 6.2, 175)):
            color = QColor(ink)
            color.setAlpha(alpha)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x * unit, y * unit, w * unit, h * unit), 2.4 * unit, 2.4 * unit)
        # little play triangle in the top-right corner
        painter.setBrush(ink)
        path = QPainterPath()
        path.moveTo(26.2 * unit, 25.9 * unit)
        path.lineTo(32.0 * unit, 29.0 * unit)
        path.lineTo(26.2 * unit, 32.1 * unit)
        path.closeSubpath()
        painter.drawPath(path)
        painter.end()


class StatusPill(QWidget):
    """Painted pill with a status dot: used for Docker, server and model states."""

    def __init__(self, text: str = "", tone: str = "muted", parent: QWidget | None = None):
        super().__init__(parent)
        self._text = text
        self._tone = tone
        self._palette = DARK
        self._font = QFont("Inter")
        self._font.setPointSize(10)
        self._font.setWeight(QFont.Weight.DemiBold)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(34)

    def set_status(self, text: str, tone: str) -> None:
        self._text = text
        self._tone = tone
        self.updateGeometry()
        self.update()

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        metrics = QFontMetrics(self._font)
        return QSize(metrics.horizontalAdvance(self._text) + 48, 34)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fg, soft = self._palette.tone(self._tone)
        rect = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        path = QPainterPath()
        path.addRoundedRect(rect, 16, 16)
        painter.fillPath(path, to_qcolor(soft))
        border = to_qcolor(fg)
        border.setAlpha(95)
        painter.setPen(QPen(border, 1))
        painter.drawPath(path)
        dot = to_qcolor(fg)
        painter.setPen(Qt.PenStyle.NoPen)
        halo = to_qcolor(fg, 55)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(18, self.height() / 2.0), 7.2, 7.2)
        painter.setBrush(dot)
        painter.drawEllipse(QPointF(18, self.height() / 2.0), 3.4, 3.4)
        painter.setPen(to_qcolor(fg))
        painter.setFont(self._font)
        text_rect = QRectF(31, 0, self.width() - 38, self.height())
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._text)
        painter.end()


class ToggleSwitch(QAbstractButton):
    """Animated on/off switch."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(42, 24)
        self._palette = DARK
        self._offset = 1.0 if checked else 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.toggled.connect(self._animate)

    def _on_anim(self, value) -> None:
        self._offset = float(value)
        self.update()

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def set_checked_silent(self, checked: bool) -> None:
        self.blockSignals(True)
        self.setChecked(checked)
        self.blockSignals(False)
        self._offset = 1.0 if checked else 0.0
        self.update()

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        p = self._palette
        if not self.isEnabled():
            track = QColor(p.surface_hi)
            knob = QColor(p.faint)
        elif self.isChecked():
            track = QColor(p.accent)
            knob = QColor(p.accent_ink)
        else:
            track = QColor(p.surface_hi)
            knob = QColor(p.muted)
        painter.setPen(QPen(QColor(p.border_hi), 1))
        painter.setBrush(track)
        painter.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 12, 12)
        x = 3.0 + self._offset * (self.width() - 24.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(knob)
        painter.drawEllipse(QRectF(x, 3.0, 18.0, 18.0))
        painter.end()


class ToggleRow(QWidget):
    """Title + optional hint on the left, switch on the right. Clicking the text toggles too."""

    toggled = Signal(bool)

    def __init__(self, title: str, hint: str = "", checked: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = DARK
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        self.title_label = make_label(title)
        self.title_label.setStyleSheet("font-weight: 600;")
        text_box.addWidget(self.title_label)
        self.hint_label = make_label(hint, "faint", wrap=True)
        self.hint_label.setVisible(bool(hint))
        text_box.addWidget(self.hint_label)
        layout.addLayout(text_box, 1)
        self.switch = ToggleSwitch(checked)
        layout.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignVCenter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.switch.toggled.connect(self.toggled)
        self.title_label.installEventFilter(self)
        self.hint_label.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.MouseButtonRelease and self.isEnabled():
            self.switch.toggle()
            return True
        return super().eventFilter(obj, event)

    def isChecked(self) -> bool:  # noqa: N802
        return self.switch.isChecked()

    def setChecked(self, value: bool) -> None:  # noqa: N802
        self.switch.setChecked(bool(value))

    def set_checked_silent(self, value: bool) -> None:
        self.switch.set_checked_silent(bool(value))

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette


class SegmentedControl(QFrame):
    changed = Signal(str)

    def __init__(self, options: Iterable[tuple[str, str]], value: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = DARK
        self._buttons: dict[str, QPushButton] = {}
        self.setProperty("segmented", True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for key, label in options:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setProperty("seg", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._on_click(k))
            self._group.addButton(btn)
            self._buttons[key] = btn
            layout.addWidget(btn)
        self.set_value(value, emit=False)

    def _on_click(self, key: str) -> None:
        if self._value != key:
            self._value = key
            self.changed.emit(key)

    def set_value(self, value: str, emit: bool = False) -> None:
        if value not in self._buttons:
            value = next(iter(self._buttons), "")
        self._value = value
        for key, btn in self._buttons.items():
            btn.setChecked(key == value)
        if emit:
            self.changed.emit(value)

    def value(self) -> str:
        return self._value

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette


class Card(QFrame):
    """Surface card with an optional title/subtitle row and right-aligned header actions."""

    def __init__(self, title: str = "", subtitle: str = "", *, margins: int = 20, spacing: int = 12,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(margins, margins, margins, margins)
        self.root.setSpacing(spacing)
        self.header_actions = QHBoxLayout()
        self.header_actions.setSpacing(8)
        if title:
            header = QHBoxLayout()
            header.setSpacing(10)
            titles = QVBoxLayout()
            titles.setSpacing(2)
            self.title_label = QLabel(title)
            self.title_label.setObjectName("cardTitle")
            titles.addWidget(self.title_label)
            self.subtitle_label = QLabel(subtitle)
            self.subtitle_label.setObjectName("muted")
            self.subtitle_label.setWordWrap(True)
            self.subtitle_label.setVisible(bool(subtitle))
            titles.addWidget(self.subtitle_label)
            header.addLayout(titles, 1)
            header.addLayout(self.header_actions, 0)
            self.root.addLayout(header)
        else:
            self.title_label = None
            self.subtitle_label = None
        self.body = QVBoxLayout()
        self.body.setSpacing(spacing)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.root.addLayout(self.body)

    def add_header_widget(self, widget: QWidget) -> None:
        self.header_actions.addWidget(widget)


class Spinner(QWidget):
    """Small indeterminate spinner for loading states."""

    def __init__(self, diameter: int = 26, parent: QWidget | None = None):
        super().__init__(parent)
        self._diameter = diameter
        self._angle = 0
        self._palette = DARK
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self.setFixedSize(diameter, diameter)

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        self._angle = (self._angle + 12) % 360
        self.update()

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = max(2.5, self._diameter * 0.11)
        rect = QRectF(width, width, self._diameter - 2 * width, self._diameter - 2 * width)
        track = QColor(self._palette.border_hi)
        painter.setPen(QPen(track, width))
        painter.drawEllipse(rect)
        pen = QPen(QColor(self._palette.accent), width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, int(-self._angle * 16), int(-110 * 16))
        painter.end()


class EmptyState(QWidget):
    """Centered illustration, title, explanation and optional action buttons."""

    def __init__(self, icon_name: str, title: str, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = DARK
        self._icon_name = icon_name
        self._icon_widget = _IconTile(icon_name, 58)
        self._title = make_label(title, "emptyTitle", align=Qt.AlignmentFlag.AlignCenter, wrap=True)
        self._text = make_label(text, "emptyText", align=Qt.AlignmentFlag.AlignCenter, wrap=True)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(8)
        self.buttons.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 36, 24, 36)
        layout.setSpacing(12)
        layout.addStretch(1)
        layout.addWidget(self._icon_widget, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self._title)
        layout.addWidget(self._text)
        layout.addSpacing(4)
        layout.addLayout(self.buttons)
        layout.addStretch(1)

    def add_button(self, widget: QWidget) -> None:
        self.buttons.addWidget(widget)

    def set_text(self, title: str, text: str) -> None:
        self._title.setText(title)
        self._text.setText(text)

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self._icon_widget.apply_theme(palette)


class _IconTile(QFrame):
    def __init__(self, icon_name: str, size: int = 56, parent: QWidget | None = None):
        super().__init__(parent)
        self._icon_name = icon_name
        self._palette = DARK
        self._size = size
        self.setFixedSize(size, size)

    def apply_theme(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        p = self._palette
        rect = QRectF(0.5, 0.5, self._size - 1, self._size - 1)
        painter.setPen(QPen(to_qcolor(p.accent, 80), 1))
        painter.setBrush(to_qcolor(p.surface_alt))
        painter.drawRoundedRect(rect, 16, 16)
        pix = icons.pixmap(self._icon_name, p.accent, int(self._size * 0.44), 1.9)
        target = QRectF(self._size * 0.28, self._size * 0.28, self._size * 0.44, self._size * 0.44)
        painter.drawPixmap(target, pix, QRectF(pix.rect()))
        painter.end()


class SelectableCard(QFrame):
    """Clickable card used for local model rows."""

    clicked = Signal()
    double_clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("rowCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("selected", False)

    def set_selected(self, selected: bool) -> None:
        if bool(self.property("selected")) != selected:
            self.setProperty("selected", selected)
            repolish(self)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)


def apply_theme_tree(widget: QWidget, palette: Palette) -> None:
    """Call apply_theme(palette) on widget and all descendants that support it."""
    candidates = [widget, *widget.findChildren(QWidget)]
    for child in candidates:
        method = getattr(child, "apply_theme", None)
        if callable(method):
            try:
                method(palette)
            except Exception:
                pass


class ConfirmDialog(QDialog):
    """Small themed modal used instead of native QMessageBox."""

    def __init__(self, parent: QWidget | None, title: str, text: str, confirm_text: str,
                 cancel_text: str | None = None, *, danger: bool = False, hide_cancel: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(430)
        self.setMaximumWidth(500)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(12)
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        heading.setWordWrap(True)
        body = QLabel(text)
        body.setObjectName("muted")
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        outer.addWidget(heading)
        outer.addWidget(body)
        outer.addSpacing(4)
        row = QHBoxLayout()
        row.addStretch(1)
        if not hide_cancel:
            cancel = AppButton(cancel_text or tr("Cancel"), "secondary", slot=self.reject)
            row.addWidget(cancel)
        confirm = AppButton(confirm_text, "danger" if danger else "primary", slot=self.accept)
        row.addWidget(confirm)
        outer.addLayout(row)

    @classmethod
    def ask(cls, parent, title: str, text: str, confirm_text: str, *, danger: bool = False,
            cancel_text: str | None = None) -> bool:
        dialog = cls(parent, title, text, confirm_text, cancel_text, danger=danger)
        return dialog.exec() == QDialog.DialogCode.Accepted

    @classmethod
    def info(cls, parent, title: str, text: str, confirm_text: str | None = None) -> None:
        dialog = cls(parent, title, text, confirm_text or tr("Got it"), hide_cancel=True)
        dialog.exec()


class Toast(QLabel):
    """Transient confirmation pill shown near the bottom of the main window."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("toast")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self._effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._effect)

    def show_message(self, text: str, msec: int = 2400) -> None:
        self.setText(text)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._timer.start(msec)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent:
            self.move((parent.width() - self.width()) // 2, parent.height() - self.height() - 64)
