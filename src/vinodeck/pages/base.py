"""Base class and shared layout helpers for pages."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from ..server_state import ServerStatus
from ..tasks import Task


def clear_layout(layout) -> None:
    """Remove and delete every widget/item from a layout (recursively for nested layouts)."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        else:
            child = item.layout()
            if child is not None:
                clear_layout(child)


def page_header(title: str, subtitle: str) -> tuple[QWidget, QVBoxLayout]:
    box = QWidget()
    box.setObjectName("transparent")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    title_label = QLabel(title)
    title_label.setObjectName("pageTitle")
    sub = QLabel(subtitle)
    sub.setObjectName("pageSubtitle")
    sub.setWordWrap(True)
    layout.addWidget(title_label)
    layout.addWidget(sub)
    return box, layout


def divider() -> QFrame:
    line = QFrame()
    line.setProperty("divider", True)
    line.setFixedHeight(1)
    line.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return line


def hline_spacer() -> QWidget:
    spacer = QWidget()
    spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    return spacer


class BasePage(QWidget):
    """A page gets a reference to the main window and is notified about tasks and server status."""

    scrollable = True

    def __init__(self, window: QWidget, *, margins: tuple[int, int, int, int] = (28, 22, 28, 26),
                 spacing: int = 16):
        super().__init__()
        self.window = window
        self.settings = window.settings
        self.runtime = window.runtime
        self.setObjectName("page")
        if self.scrollable:
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.setSpacing(0)
            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(True)
            self.scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.content = QWidget()
            self.content.setObjectName("page")
            self.scroll.setWidget(self.content)
            outer.addWidget(self.scroll)
            self.layout_root = QVBoxLayout(self.content)
            self.layout_root.setContentsMargins(*margins)
            self.layout_root.setSpacing(spacing)
        else:
            self.content = self
            self.layout_root = QVBoxLayout(self)
            self.layout_root.setContentsMargins(*margins)
            self.layout_root.setSpacing(spacing)

    # --- hooks ---------------------------------------------------------------
    def on_show(self) -> None:
        pass

    def on_task_finished(self, task: Task, ok: bool) -> None:
        pass

    def on_status_changed(self, status: ServerStatus) -> None:
        pass

    def shutdown(self) -> None:
        pass
