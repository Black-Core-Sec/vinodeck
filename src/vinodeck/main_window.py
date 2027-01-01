"""Main window: sidebar navigation, top status bar, pages and the global console."""
from __future__ import annotations

import html
import threading
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QIcon
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QSizePolicy, QStackedWidget, QTextEdit, QVBoxLayout, QWidget)

from . import APP_NAME, __version__
from .config import API_PREFIX, CONTAINER_NAME, Settings
from .hardware import HardwareInfo, detect_hardware
from .i18n import language, set_language, tr
from .resources import find_asset
from .runtime import ContainerRuntime
from .server_state import ServerStatus, inspect_server
from .tasks import Task, TaskCenter
from .theme import DARK, Palette, build_qss, load_fonts, resolve_theme
from .widgets import (AppButton, IconButton, LogoWidget, NavButton, StatusPill, Toast, apply_theme_tree, make_label)
from .pages.base import clear_layout


class StatusThread(QThread):
    """Polls Docker and the OVMS REST API off the UI thread."""

    status_ready = Signal(object)

    def __init__(self, runtime: ContainerRuntime, settings: Settings, parent=None):
        super().__init__(parent)
        self.runtime = runtime
        self.settings = settings
        self._stop = threading.Event()
        self._wake = threading.Event()

    def wake(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                status = inspect_server(self.runtime, self.settings)
            except Exception as exc:  # never let polling die
                status = ServerStatus(port=self.settings.port, state="docker_unavailable", error=str(exc))
            if self._stop.is_set():
                break
            self.status_ready.emit(status)
            self._wake.wait(3.5)
            self._wake.clear()


class MainWindow(QMainWindow):
    log_message = Signal(str, str)

    def __init__(self, settings: Settings | None = None, runtime: ContainerRuntime | None = None):
        super().__init__()
        self.settings = settings if settings is not None else Settings.load()
        self.runtime = runtime or ContainerRuntime()
        self.task_center = TaskCenter(self)
        self.palette_obj: Palette = DARK
        self.hardware_info: HardwareInfo = detect_hardware()
        self.server_status = ServerStatus(port=self.settings.port)
        self.pages: dict[str, QWidget] = {}
        self.nav_buttons: dict[str, NavButton] = {}
        self.current_page_key = ""
        self._console_open = True
        self._closed = False
        self._log_ready = False

        self.setWindowTitle(f"{APP_NAME} {__version__}")
        icon_path = find_asset("vinodeck.png")
        if icon_path:
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(1440, 900)
        self.setMinimumSize(1180, 740)

        self._build_shell()
        self._build_pages()
        self._wire()
        self.log_message.connect(self._append_log)

        self.apply_theme()
        self.show_page("server")

        self.status_thread = StatusThread(self.runtime, self.settings, self)
        self.status_thread.status_ready.connect(self._on_status_ready)
        self.status_thread.start()
        self._log_ready = True

        self._clock = QTimer(self)
        self._clock.setInterval(30_000)
        self._clock.timeout.connect(self._refresh_sidebar_endpoint)
        self._clock.start()

    # ------------------------------------------------------------------ shell
    def _build_shell(self) -> None:
        root = QWidget()
        root.setObjectName("appRoot")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- sidebar ---------------------------------------------------------
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(240)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 18, 16, 16)
        side.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(11)
        self.logo = LogoWidget(40)
        brand_row.addWidget(self.logo)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(1)
        brand_title = QLabel(APP_NAME)
        brand_title.setObjectName("brandTitle")
        brand_sub = QLabel(tr("OpenVINO Model Server"))
        brand_sub.setObjectName("brandSub")
        brand_text.addWidget(brand_title)
        brand_text.addWidget(brand_sub)
        brand_row.addLayout(brand_text, 1)
        side.addLayout(brand_row)
        side.addSpacing(18)

        nav_caption = make_label(tr("WORKSPACE"), "sectionLabel")
        side.addWidget(nav_caption)
        side.addSpacing(2)
        nav_items = [
            ("server", tr("Server"), "server"),
            ("catalog", tr("Model catalog"), "compass"),
            ("converter", tr("Converter"), "wand"),
            ("library", tr("Local library"), "box"),
            ("playground", tr("Playground"), "flask"),
            ("settings", tr("Settings"), "sliders"),
        ]
        for key, label, icon_name in nav_items:
            btn = NavButton(label, icon_name)
            btn.clicked.connect(lambda _=False, k=key: self.show_page(k))
            self.nav_buttons[key] = btn
            side.addWidget(btn)
        side.addStretch(1)

        # --- sidebar endpoint card -------------------------------------------
        self.side_card = QFrame()
        self.side_card.setObjectName("rowCard")
        card_layout = QVBoxLayout(self.side_card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        card_layout.setSpacing(7)
        caption = make_label(tr("ENDPOINT"), "sectionLabel")
        card_layout.addWidget(caption)
        self.side_url = QLabel("")
        self.side_url.setObjectName("endpointUrl")
        self.side_url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.side_url.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        card_layout.addWidget(self.side_url)
        self.side_dot_row = QHBoxLayout()
        self.side_dot_row.setSpacing(6)
        self.side_dot = QLabel("●")
        self.side_dot.setStyleSheet("font-size: 11px;")
        self.side_dot_row.addWidget(self.side_dot)
        self.side_state = QLabel("")
        self.side_state.setObjectName("muted")
        self.side_state.setStyleSheet("font-size: 12px;")
        self.side_dot_row.addWidget(self.side_state, 1)
        self.btn_side_copy = IconButton(tr("Copy endpoint URL"), "copy", self.copy_endpoint, size=26, icon_size=14)
        self.side_dot_row.addWidget(self.btn_side_copy)
        card_layout.addLayout(self.side_dot_row)
        side.addWidget(self.side_card)
        side.addSpacing(4)
        self.version_label = make_label(tr("Version {version} · MIT license").format(version=__version__), "faint")
        self.version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side.addWidget(self.version_label)

        outer.addWidget(sidebar)

        # --- main column -----------------------------------------------------
        main_col = QVBoxLayout()
        main_col.setContentsMargins(0, 0, 0, 0)
        main_col.setSpacing(0)
        outer.addLayout(main_col, 1)

        topbar = QFrame()
        topbar.setObjectName("topbar")
        topbar.setFixedHeight(56)
        top = QHBoxLayout(topbar)
        top.setContentsMargins(28, 0, 22, 0)
        top.setSpacing(10)
        self.crumb = QLabel("")
        self.crumb.setObjectName("muted")
        self.crumb.setStyleSheet("font-size: 12px; font-weight: 600;")
        top.addWidget(self.crumb)
        top.addStretch(1)
        self.task_spin_label = QLabel("")
        self.task_spin_label.setObjectName("muted")
        self.task_spin_label.setStyleSheet("font-size: 12px;")
        self.task_spin_label.hide()
        top.addWidget(self.task_spin_label)
        self.pill_server = StatusPill(tr("Server stopped"), "muted")
        self.pill_server.setToolTip(tr("Managed OVMS server"))
        top.addWidget(self.pill_server)
        self.pill_docker = StatusPill(tr("Docker"), "muted")
        top.addWidget(self.pill_docker)
        self.btn_console = AppButton(tr("Console"), "toggle", "terminal", slot=self.toggle_console, checkable=True,
                                     icon_size=15)
        self.btn_console.setChecked(True)
        self.btn_console.setToolTip(tr("Show or hide the task console"))
        top.addWidget(self.btn_console)
        main_col.addWidget(topbar)

        self.stack = QStackedWidget()
        main_col.addWidget(self.stack, 1)

        # --- console panel ---------------------------------------------------
        self.console_panel = QFrame()
        self.console_panel.setObjectName("consolePanel")
        self.console_panel.setFixedHeight(208)
        console_layout = QVBoxLayout(self.console_panel)
        console_layout.setContentsMargins(20, 8, 16, 10)
        console_layout.setSpacing(4)
        console_head = QHBoxLayout()
        console_head.setSpacing(6)
        console_caption = make_label(tr("CONSOLE"), "sectionLabel")
        console_head.addWidget(console_caption)
        self.console_hint = make_label("", "faint")
        self.console_hint.setStyleSheet("font-size: 11px;")
        console_head.addWidget(self.console_hint)
        console_head.addStretch(1)
        self.btn_console_copy = AppButton(tr("Copy"), "ghost", "copy", slot=self.copy_console, icon_size=13)
        self.btn_console_copy.setStyleSheet("padding: 4px 8px; font-size: 12px;")
        self.btn_console_clear = AppButton(tr("Clear"), "ghost", "trash", slot=self.clear_console, icon_size=13)
        self.btn_console_clear.setStyleSheet("padding: 4px 8px; font-size: 12px;")
        self.btn_console_hide = IconButton(tr("Hide console"), "chevron-down", self.toggle_console, size=28, icon_size=15)
        console_head.addWidget(self.btn_console_copy)
        console_head.addWidget(self.btn_console_clear)
        console_head.addWidget(self.btn_console_hide)
        console_layout.addLayout(console_head)
        self.console = QTextEdit()
        self.console.setObjectName("consoleView")
        self.console.setReadOnly(True)
        self.console.setFrameShape(QFrame.Shape.NoFrame)
        self.console.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.console.document().setMaximumBlockCount(1200)
        self.console.setAcceptRichText(True)
        console_layout.addWidget(self.console, 1)
        main_col.addWidget(self.console_panel)

    # ------------------------------------------------------------------ pages
    def _build_pages(self) -> None:
        from .pages.catalog import CatalogPage
        from .pages.converter import ConverterPage
        from .pages.library import LibraryPage
        from .pages.playground import PlaygroundPage
        from .pages.server import ServerPage
        from .pages.settings import SettingsPage

        for key, cls in (("server", ServerPage), ("catalog", CatalogPage), ("converter", ConverterPage),
                         ("library", LibraryPage), ("playground", PlaygroundPage), ("settings", SettingsPage)):
            page = cls(self)
            self.pages[key] = page
            self.stack.addWidget(page)

    def _wire(self) -> None:
        self.task_center.started.connect(self._on_task_started)
        self.task_center.finished.connect(self._on_task_finished)

    # ------------------------------------------------------------------- theme
    def apply_theme(self) -> None:
        palette = resolve_theme(self.settings.theme)
        self.palette_obj = palette
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_qss(palette))
        apply_theme_tree(self, palette)
        self.console.setStyleSheet(
            f"QTextEdit#consoleView {{ background: transparent; border: none; color: {palette.muted}; }}")
        self._refresh_sidebar_endpoint()
        self._update_pills()

    def set_theme(self, preference: str) -> None:
        self.settings.theme = preference
        self.settings.save()
        self.apply_theme()
        if hasattr(QGuiApplication, "styleHints"):
            try:
                QGuiApplication.styleHints().colorSchemeChanged.connect(self._on_system_scheme_changed)
            except Exception:
                pass

    def _on_system_scheme_changed(self, *_args) -> None:
        if self.settings.theme == "system":
            self.apply_theme()

    # ------------------------------------------------------------------- pages
    def show_page(self, key: str) -> None:
        if key not in self.pages:
            return
        self.current_page_key = key
        page = self.pages[key]
        self.stack.setCurrentWidget(page)
        for name, button in self.nav_buttons.items():
            button.blockSignals(True)
            button.setChecked(name == key)
            button.blockSignals(False)
            button._refresh_icon()
        titles = {"server": tr("Server"), "catalog": tr("Model catalog"), "converter": tr("Converter"),
                  "library": tr("Local library"), "playground": tr("Playground"), "settings": tr("Settings")}
        self.crumb.setText(f"{APP_NAME}   /   {titles.get(key, key)}")
        page.on_show()

    # ------------------------------------------------------------------ status
    def _on_status_ready(self, status: ServerStatus) -> None:
        if self._closed:
            return
        self.server_status = status
        page = self.pages.get(self.current_page_key)
        self._update_pills()
        self._refresh_sidebar_endpoint()
        for pg in self.pages.values():
            try:
                pg.on_status_changed(status)
            except Exception as exc:  # a page bug must not break polling
                self.log(tr("Status update error: {error}").format(error=exc), "err")

    def refresh_status(self) -> None:
        if hasattr(self, "status_thread") and self.status_thread.isRunning():
            self.status_thread.wake()

    def _update_pills(self) -> None:
        status = self.server_status
        self.pill_server.set_status(status.label, status.tone)
        self.pill_server.setToolTip(status.detail or status.error or status.label)
        docker_name = self.runtime.display_name
        if status.state == "docker_missing":
            self.pill_docker.set_status(tr("{runtime} not found").format(runtime=docker_name), "red")
        elif status.state == "docker_unavailable":
            self.pill_docker.set_status(tr("{runtime} unavailable").format(runtime=docker_name), "red")
        else:
            version = status.runtime_version
            self.pill_docker.set_status(
                tr("{runtime} {version}").format(runtime=docker_name, version=version).strip(), "green")
        self.pill_docker.setToolTip(status.error or tr("Container runtime status"))

    def _refresh_sidebar_endpoint(self) -> None:
        status = self.server_status
        self.side_url.setText(f"127.0.0.1:{self.settings.port}{API_PREFIX}")
        tone = status.tone
        color = self.palette_obj.tone(tone)[0]
        self.side_dot.setStyleSheet(f"font-size: 11px; color: {color};")
        self.side_state.setText(status.label)

    def refresh_hardware_info(self) -> HardwareInfo:
        self.hardware_info = detect_hardware()
        return self.hardware_info

    # ------------------------------------------------------------------- tasks
    def run_task(self, task: Task) -> Task:
        return self.task_center.run(task)

    def _on_task_started(self, task: Task) -> None:
        task.message.connect(self._on_task_message)
        if task.title.startswith("_"):
            return
        self.task_spin_label.setText(tr("Running: {title}").format(title=self._task_label(task.title)))
        self.task_spin_label.show()

    def _on_task_message(self, text: str, level: str) -> None:
        if level == "dl":
            return
        self.log(text, level)

    def _on_task_finished(self, task: Task, ok: bool) -> None:
        others = [t for t in self.task_center.tasks if not t.title.startswith("_")]
        if others:
            self.task_spin_label.setText(tr("Running: {title}").format(title=self._task_label(others[-1].title)))
        else:
            self.task_spin_label.hide()
        for page in self.pages.values():
            try:
                page.on_task_finished(task, ok)
            except Exception as exc:
                self.log(tr("Task callback error: {error}").format(error=exc), "err")
        if task.title in ("image-pull", "server-start", "server-stop", "docker-pull", "deployment-config"):
            self.refresh_status()
        if task.title.startswith("pull:") or task.title in ("delete-model", "catalog-download"):
            self.refresh_status()

    @staticmethod
    def _task_label(title: str) -> str:
        if title.startswith("pull:"):
            return tr("Downloading {repo}").format(repo=title[5:])
        return {
            "server-start": tr("Starting server"),
            "server-stop": tr("Stopping server"),
            "api-test": tr("Testing API"),
            "catalog-fetch": tr("Loading catalog"),
            "model-details": tr("Loading model details"),
            "image-pull": tr("Pulling OVMS image"),
            "converter-image-pull": tr("Pulling converter image"),
            "convert-model": tr("Converting model"),
            "delete-model": tr("Deleting model"),
            "chat": tr("Generating reply"),
            "embed": tr("Computing embeddings"),
            "speed": tr("Measuring speed"),
            "image": tr("Generating image"),
            "runtime-check": tr("Checking runtime"),
            "runtime-version": tr("Checking runtime"),
        }.get(title, title)

    # ----------------------------------------------------------------- console
    def log(self, text: str, level: str = "info") -> None:
        if not self._log_ready:
            return
        self.log_message.emit(str(text), level)

    def _append_log(self, text: str, level: str) -> None:
        palette = self.palette_obj
        colors = {
            "cmd": palette.accent, "err": palette.red, "ok": palette.green, "warn": palette.amber,
            "head": palette.text, "info": palette.muted, "muted": palette.faint,
        }
        color = colors.get(level, palette.muted)
        stamp = time.strftime("%H:%M:%S")
        body = html.escape(text).replace("\n", "<br>")
        weight = "600" if level in ("head", "cmd", "ok") else "400"
        top = "8px" if level == "head" else "0px"
        self.console.append(
            f"<div style='margin-top:{top}; white-space:pre-wrap;'>"
            f"<span style='color:{palette.faint};'>{stamp}</span>&nbsp;&nbsp;"
            f"<span style='color:{color}; font-weight:{weight};'>{body}</span></div>")
        bar = self.console.verticalScrollBar()
        bar.setValue(bar.maximum())

    def toggle_console(self) -> None:
        self._console_open = not self._console_open
        self.console_panel.setVisible(self._console_open)
        self.btn_console.set_checked_silent(self._console_open)
        self.btn_console.setText(tr("Console"))

    def clear_console(self) -> None:
        self.console.clear()

    def copy_console(self) -> None:
        self.copy_text(self.console.toPlainText(), tr("Console copied"))

    # ------------------------------------------------------------------ helpers
    def toast(self, text: str) -> None:
        if not hasattr(self, "_toast"):
            self._toast = Toast(self)
        self._toast.show_message(text)

    def copy_text(self, text: str, message: str = "") -> None:
        QApplication.clipboard().setText(text)
        if message:
            self.toast(message)

    def copy_endpoint(self) -> None:
        self.copy_text(f"http://127.0.0.1:{self.settings.port}{API_PREFIX}", tr("Endpoint URL copied"))

    def open_url(self, url: str) -> None:
        QDesktopServices.openUrl(QUrl(url))

    def open_path(self, path: str) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def settings_changed(self) -> None:
        """Persist settings and let the status poller and pages react to new port / models dir."""
        self.settings.save()
        self._refresh_sidebar_endpoint()
        self.refresh_status()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._toast.reposition()

    # ------------------------------------------------------------------- close
    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        running = [t for t in self.task_center.tasks if not t.title.startswith("_")]
        if running and any(t.title in ("server-start",) for t in running):
            pass
        try:
            self.status_thread.stop()
            self.status_thread.wait(1500)
        except Exception:
            pass
        try:
            for page in self.pages.values():
                page.shutdown()
        except Exception:
            pass
        self.task_center.shutdown(1500)
        super().closeEvent(event)
