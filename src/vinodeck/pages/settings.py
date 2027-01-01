"""Settings page: appearance, Docker runtime, image, server defaults and data folders."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, config
from ..i18n import language, tr
from ..runtime import RuntimeStatus, friendly_docker_error
from ..tasks import Task
from ..widgets import AppButton, Badge, Card, ConfirmDialog, LogoWidget, SegmentedControl, ToggleRow, make_label
from .base import BasePage, divider, page_header

IMAGE_PRESETS = (
    "openvino/model_server:latest-gpu",
    "openvino/model_server:latest",
    "openvino/model_server:latest-gpu-async",
)

MANJARO_COMMANDS = "sudo pacman -S docker docker-buildx\nsudo systemctl enable --now docker\nsudo usermod -aG docker $USER"


class SettingsPage(BasePage):
    def __init__(self, window):
        super().__init__(window)
        self.rt: RuntimeStatus | None = None
        self.image_available: bool | None = None
        self.runtime_task: Task | None = None
        self.image_task: Task | None = None
        self._loading = True
        self._build()
        self._loading = False
        QTimer.singleShot(250, self.refresh_runtime)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.layout_root.addWidget(page_header(
            tr("Settings"),
            tr("Runtime, image, network defaults, model folder and appearance. Most changes apply to the next "
               "server start."))[0])

        # --- appearance ------------------------------------------------------
        appearance = Card(tr("Appearance"), tr("Theme changes apply immediately. The interface language is switched "
                                                "after a restart."))
        self.theme_seg = SegmentedControl([("dark", tr("Dark")), ("light", tr("Light")), ("system", tr("System"))],
                                          self.settings.theme)
        self.theme_seg.changed.connect(self._on_theme_changed)
        appearance.body.addWidget(self._row(tr("Theme"), tr("Dark is tuned for long sessions; System follows your "
                                                            "desktop's colour scheme."), self.theme_seg))
        appearance.body.addWidget(divider())
        current_lang = self.settings.language
        self.lang_seg = SegmentedControl([("", tr("System")), ("en", "English"), ("ru", "Русский")], current_lang)
        self.lang_seg.changed.connect(self._on_language_changed)
        lang_control = QWidget()
        lang_control.setObjectName("transparent")
        lang_layout = QVBoxLayout(lang_control)
        lang_layout.setContentsMargins(0, 0, 0, 0)
        lang_layout.setSpacing(4)
        lang_layout.addWidget(self.lang_seg, 0, Qt.AlignmentFlag.AlignRight)
        self.lang_note = make_label("", "warnText")
        self.lang_note.setStyleSheet("font-size: 11px;")
        self.lang_note.hide()
        lang_layout.addWidget(self.lang_note, 0, Qt.AlignmentFlag.AlignRight)
        appearance.body.addWidget(self._row(tr("Language"), tr("System uses your desktop locale when it is Russian "
                                                              "or English; otherwise English."), lang_control))
        self.layout_root.addWidget(appearance)

        # --- runtime ---------------------------------------------------------
        runtime_card = Card(tr("Container runtime"),
                            tr("VinoDeck runs OpenVINO Model Server in Docker (Podman is picked up as a fallback). "
                               "The daemon must be running and your user needs access to it."))
        self.rt_badge = Badge(tr("Checking…"), "muted")
        runtime_card.add_header_widget(self.rt_badge)
        self.btn_rt_refresh = AppButton(tr("Check again"), "secondary", "refresh", slot=self.refresh_runtime, icon_size=14)
        runtime_card.add_header_widget(self.btn_rt_refresh)
        self.rt_detail = make_label(tr("Looking for Docker…"), "muted", wrap=True, selectable=True)
        runtime_card.body.addWidget(self.rt_detail)
        self.install_box = QFrame()
        self.install_box.setProperty("inset", True)
        install_layout = QVBoxLayout(self.install_box)
        install_layout.setContentsMargins(14, 12, 10, 12)
        install_layout.setSpacing(8)
        inst_head = QHBoxLayout()
        inst_head.setSpacing(8)
        inst_title = make_label(tr("Install Docker on Manjaro / Arch"), None)
        inst_title.setStyleSheet("font-weight: 600;")
        inst_head.addWidget(inst_title)
        inst_head.addStretch(1)
        inst_head.addWidget(AppButton(tr("Copy commands"), "ghost", "copy",
                                      slot=lambda: self.window.copy_text(MANJARO_COMMANDS, tr("Commands copied")),
                                      icon_size=13))
        install_layout.addLayout(inst_head)
        commands = QLabel(MANJARO_COMMANDS)
        commands.setObjectName("mono")
        commands.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        commands.setStyleSheet("font-size: 12px;")
        install_layout.addWidget(commands)
        note = make_label(tr("After adding yourself to the docker group, log out and back in (or reboot) so the "
                             "new group membership takes effect."), "faint", wrap=True)
        note.setStyleSheet("font-size: 11px;")
        install_layout.addWidget(note)
        runtime_card.body.addWidget(self.install_box)
        self.layout_root.addWidget(runtime_card)

        # --- image -----------------------------------------------------------
        image_card = Card(tr("OVMS Docker image"),
                          tr("Used for the server, for model downloads and for configuration. The GPU image also "
                             "runs on CPU-only machines and enables Intel GPU / NPU when available."))
        self.image_badge = Badge("", "muted")
        self.image_badge.hide()
        image_card.add_header_widget(self.image_badge)
        image_row = QHBoxLayout()
        image_row.setSpacing(8)
        self.image_combo = QComboBox()
        self.image_combo.setEditable(True)
        self.image_combo.addItems(IMAGE_PRESETS)
        self.image_combo.setCurrentText(self.settings.image)
        self.image_combo.setMinimumWidth(360)
        line_edit = self.image_combo.lineEdit()
        if line_edit is not None:
            line_edit.setObjectName("pathInput")
            line_edit.editingFinished.connect(self._on_image_edited)
        self.image_combo.activated.connect(lambda _i: self._on_image_edited())
        image_row.addWidget(self.image_combo, 1)
        self.btn_image_check = AppButton(tr("Check"), "secondary", "scan", slot=self.check_image, icon_size=14)
        image_row.addWidget(self.btn_image_check)
        self.btn_image_pull = AppButton(tr("Pull image"), "primary", "download", slot=self.pull_image, icon_size=14)
        image_row.addWidget(self.btn_image_pull)
        image_card.body.addLayout(image_row)
        self.image_status = make_label("", "faint", wrap=True)
        self.image_status.setStyleSheet("font-size: 11px;")
        image_card.body.addWidget(self.image_status)
        self.layout_root.addWidget(image_card)

        # --- converter image -------------------------------------------------
        converter_card = Card(tr("Converter image"),
                              tr("Separate image used by the Converter page. It bundles optimum-cli, OpenVINO "
                                 "and CPU PyTorch so the rest of VinoDeck stays small. Change it to use a local "
                                 "build or a mirror."))
        conv_row = QHBoxLayout()
        conv_row.setSpacing(8)
        self.converter_image_combo = QComboBox()
        self.converter_image_combo.setEditable(True)
        self.converter_image_combo.addItems([
            config.DEFAULT_CONVERTER_IMAGE,
            f"{config.CONVERTER_IMAGE_REPOSITORY}:latest",
        ])
        self.converter_image_combo.setCurrentText(self.settings.converter_image)
        self.converter_image_combo.setMinimumWidth(360)
        conv_line = self.converter_image_combo.lineEdit()
        if conv_line is not None:
            conv_line.setObjectName("pathInput")
            conv_line.editingFinished.connect(self._on_converter_image_edited)
        self.converter_image_combo.activated.connect(lambda _i: self._on_converter_image_edited())
        conv_row.addWidget(self.converter_image_combo, 1)
        self.btn_converter_go = AppButton(tr("Open converter"), "secondary", "wand",
                                          slot=lambda: self.window.show_page("converter"), icon_size=14)
        conv_row.addWidget(self.btn_converter_go)
        converter_card.body.addLayout(conv_row)
        conv_note = make_label(
            tr("By default the image tag follows the VinoDeck version (currently {version}). "
               "Choose latest or type a local build or mirror.").format(version=__version__),
            "faint", wrap=True)
        conv_note.setStyleSheet("font-size: 11px;")
        converter_card.body.addWidget(conv_note)
        self.layout_root.addWidget(converter_card)

        # --- server defaults -------------------------------------------------
        defaults = Card(tr("Server defaults"),
                        tr("Network and logging options stored with your deployment. If the server is running, "
                           "restart it to apply them."))
        port_control = QWidget()
        port_control.setObjectName("transparent")
        port_layout = QHBoxLayout(port_control)
        port_layout.setContentsMargins(0, 0, 0, 0)
        port_layout.setSpacing(6)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(self.settings.port)
        self.port_spin.setFixedWidth(110)
        self.port_spin.setToolTip(tr("Port published on the host for the OVMS REST API (1024–65535)."))
        self.port_spin.editingFinished.connect(self._on_port_edited)
        port_layout.addWidget(self.port_spin)
        defaults.body.addWidget(self._row(
            tr("REST API port"),
            tr("Published on the host for the OVMS REST API (1024–65535). The endpoint URL and the published "
               "container port both use it."),
            port_control))
        defaults.body.addWidget(divider())
        self.toggle_localhost = ToggleRow(
            tr("Localhost only"),
            tr("Publish the API on 127.0.0.1. Turn off to reach OVMS from other machines or from Open WebUI running "
               "in Docker."), self.settings.localhost_only)
        self.toggle_localhost.toggled.connect(self._on_localhost_toggled)
        defaults.body.addWidget(self.toggle_localhost)
        defaults.body.addWidget(divider())
        self.toggle_verbose = ToggleRow(tr("Verbose log"), tr("Start OVMS with DEBUG log level for troubleshooting."),
                                        self.settings.verbose)
        self.toggle_verbose.toggled.connect(self._on_verbose_toggled)
        defaults.body.addWidget(self.toggle_verbose)
        defaults.body.addWidget(divider())

        path_control = QWidget()
        path_control.setObjectName("transparent")
        path_layout = QHBoxLayout(path_control)
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.setSpacing(6)
        self.models_edit = QLineEdit(self.settings.models_dir)
        self.models_edit.setObjectName("pathInput")
        self.models_edit.setMinimumWidth(330)
        self.models_edit.setClearButtonEnabled(False)
        self.models_edit.editingFinished.connect(self._on_models_dir_edited)
        path_layout.addWidget(self.models_edit, 1)
        path_layout.addWidget(AppButton(tr("Browse"), "secondary", "folder", slot=self.browse_models_dir, icon_size=14))
        path_layout.addWidget(AppButton(tr("Open"), "ghost", "external", slot=self.open_models_dir, icon_size=14))
        models_row = QVBoxLayout()
        models_row.setSpacing(8)
        models_row.addWidget(self._row(
            tr("Models folder"),
            tr("Where downloaded and local models live. OVMS reads them from here; you can point it at an existing "
               "collection."), None))
        models_row.addWidget(path_control)
        defaults.body.addLayout(models_row)
        self.layout_root.addWidget(defaults)

        # --- data ------------------------------------------------------------
        data_card = Card(tr("Data and maintenance"),
                         tr("VinoDeck keeps its settings, catalog cache and generated deployments in XDG folders."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        rows = [
            (tr("Settings"), str(config.state_file())),
            (tr("Catalog cache"), str(config.catalog_cache_file())),
            (tr("Deployment"), str(config.deployment_dir())),
            (tr("Data"), str(config.data_dir())),
        ]
        for idx, (caption, value) in enumerate(rows):
            grid.addWidget(make_label(caption.upper(), "kpiLabel"), idx, 0, Qt.AlignmentFlag.AlignTop)
            val = make_label(value, "mono", wrap=True, selectable=True)
            val.setStyleSheet("font-size: 11px;")
            grid.addWidget(val, idx, 1)
        grid.setColumnStretch(1, 1)
        data_card.body.addLayout(grid)
        data_buttons = QHBoxLayout()
        data_buttons.setSpacing(8)
        data_buttons.addWidget(AppButton(tr("Open settings folder"), "secondary", "folder",
                                         slot=lambda: self.window.open_path(str(config.config_dir())), icon_size=14))
        data_buttons.addWidget(AppButton(tr("Clear catalog cache"), "secondary", "trash", slot=self.clear_caches,
                                         icon_size=14))
        data_buttons.addStretch(1)
        data_card.body.addLayout(data_buttons)
        self.layout_root.addWidget(data_card)

        # --- about -----------------------------------------------------------
        about = Card()
        about_row = QHBoxLayout()
        about_row.setSpacing(14)
        logo = LogoWidget(46)
        about_row.addWidget(logo, 0, Qt.AlignmentFlag.AlignTop)
        text_col = QVBoxLayout()
        text_col.setSpacing(4)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = QLabel(f"{APP_NAME} {__version__}")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        title_row.addWidget(title)
        title_row.addWidget(Badge(tr("MIT license"), "teal"))
        title_row.addStretch(1)
        text_col.addLayout(title_row)
        desc = make_label(
            tr("A desktop cockpit for OpenVINO Model Server in Docker: pick local models, choose an accelerator and "
               "get an OpenAI-compatible endpoint for chat, embeddings and more. An independent application, not "
               "affiliated with Intel or the OVMS project."), "muted", wrap=True)
        text_col.addWidget(desc)
        links = QHBoxLayout()
        links.setSpacing(8)
        links.addWidget(AppButton(tr("OVMS documentation"), "secondary", "book",
                                  slot=lambda: self.window.open_url(
                                      "https://openvinotoolkit.github.io/openvino_model_server/"), icon_size=14))
        links.addWidget(AppButton(tr("OpenVINO models on Hugging Face"), "secondary", "globe",
                                  slot=lambda: self.window.open_url(
                                      "https://huggingface.co/OpenVINO"), icon_size=14))
        links.addStretch(1)
        text_col.addLayout(links)
        about_row.addLayout(text_col, 1)
        about.body.addLayout(about_row)
        self.layout_root.addWidget(about)
        self.layout_root.addStretch(1)

        self._sync_rt_buttons()

    @staticmethod
    def _row(title: str, hint: str, control: QWidget | None) -> QWidget:
        row = QWidget()
        row.setObjectName("transparent")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        text = QVBoxLayout()
        text.setSpacing(2)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: 600;")
        text.addWidget(title_label)
        if hint:
            hint_label = make_label(hint, "faint", wrap=True)
            hint_label.setStyleSheet("font-size: 12px;")
            text.addWidget(hint_label)
        layout.addLayout(text, 1)
        if control is not None:
            layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    # ------------------------------------------------------------- appearance
    def _on_theme_changed(self, value: str) -> None:
        self.settings.theme = value
        self.window.set_theme(value)

    def _on_language_changed(self, value: str) -> None:
        if value == self.settings.language:
            return
        self.settings.language = value
        self.settings.save()
        self.lang_note.setText(tr("Language: {lang}. Restart VinoDeck to apply.").format(
            lang={"": tr("System"), "en": "English", "ru": "Русский"}.get(value, value)))
        self.lang_note.show()
        self.window.toast(tr("Language saved · restart the app to apply"))

    # ---------------------------------------------------------------- runtime
    def refresh_runtime(self) -> None:
        if self.runtime_task and self.runtime_task.isRunning():
            return
        image = self.settings.image
        self.rt_badge.set(tr("Checking…"), "muted")
        self.rt_detail.setText(tr("Looking for Docker…"))
        self.install_box.hide()
        self._sync_rt_buttons()

        def job(t: Task):
            rt = self.runtime.status()
            available = runtime_image_available(self.runtime, image) if rt.ready else False
            return rt, available

        task = Task("runtime-check", job)
        task.succeeded.connect(self._on_runtime_checked)
        self.runtime_task = task
        self.window.run_task(task)

    def _on_runtime_checked(self, payload) -> None:
        rt, available = payload
        self.runtime_task = None
        self.rt = rt
        self.image_available = available if rt.ready else None
        name = self.runtime.display_name
        if not rt.installed:
            self.rt_badge.set(tr("{runtime} not found").format(runtime=name), "red")
            self.rt_detail.setText(rt.error or tr("Install Docker and try again."))
            self.install_box.show()
        elif not rt.daemon_ok:
            self.rt_badge.set(tr("Daemon is not running"), "red")
            self.rt_detail.setText(rt.error or tr("Start the Docker daemon and try again."))
            self.install_box.show()
        else:
            self.rt_badge.set(tr("{runtime} {version} is ready").format(runtime=name, version=rt.version or ""), "green")
            self.rt_detail.setText(tr("Running as {user}. Containers are started with your user id so files in the "
                                      "model folder stay yours.").format(user=os.environ.get("USER") or str(os.getuid())))
            self.install_box.hide()
        self._update_image_status()
        self._sync_rt_buttons()

    def _update_image_status(self) -> None:
        if self.image_available is None:
            self.image_badge.hide()
            self.image_status.setText("")
            return
        image = self.settings.image
        if self.image_available:
            self.image_badge.set(tr("Available locally"), "green")
            self.image_badge.show()
            self.image_status.setText(tr("“{image}” is present in the local {runtime} image store.").format(
                image=image, runtime=self.runtime.display_name))
        else:
            self.image_badge.set(tr("Not pulled yet"), "amber")
            self.image_badge.show()
            self.image_status.setText(tr("“{image}” is not in the local image store. Press “Pull image” or just start "
                                         "the server — it will be pulled automatically.").format(image=image))

    def _sync_rt_buttons(self) -> None:
        ready = bool(self.rt and self.rt.ready)
        pulling = bool(self.image_task and self.image_task.isRunning())
        self.btn_image_check.setEnabled(ready and not pulling)
        self.btn_image_pull.setEnabled(ready and not pulling)
        self.btn_image_pull.setText(tr("Pulling…") if pulling else tr("Pull image"))

    def _on_image_edited(self) -> None:
        value = self.image_combo.currentText().strip()
        if not value:
            self.image_combo.setCurrentText(self.settings.image)
            return
        if value == self.settings.image:
            return
        self.settings.image = value
        self.settings.save()
        self.image_available = None
        self.image_badge.hide()
        self.image_status.setText("")
        self.window.toast(tr("Image updated"))
        if self.rt and self.rt.ready:
            self.check_image()

    def _on_converter_image_edited(self) -> None:
        value = self.converter_image_combo.currentText().strip()
        if not value:
            self.converter_image_combo.setCurrentText(self.settings.converter_image)
            return
        if value == self.settings.converter_image:
            return
        self.settings.converter_image = value
        self.settings.save()
        converter = self.window.pages.get("converter")
        if converter is not None:
            converter.image_available = None
            converter.check_image()
        self.window.toast(tr("Converter image updated"))

    def check_image(self) -> None:
        if not (self.rt and self.rt.ready):
            return
        if self.image_task and self.image_task.isRunning():
            return
        image = self.settings.image
        self.image_status.setText(tr("Checking the local image store…"))
        self.image_badge.set(tr("Checking…"), "muted")
        self.image_badge.show()

        def job(t: Task):
            return runtime_image_available(self.runtime, image)

        task = Task("image-check", job)
        task.succeeded.connect(self._on_image_checked)
        task.failed.connect(lambda err: self._on_image_checked(False))
        self.image_task = task
        self.window.run_task(task)
        self._sync_rt_buttons()

    def _on_image_checked(self, available: bool) -> None:
        self.image_task = None
        self.image_available = bool(available)
        self._update_image_status()
        self._sync_rt_buttons()

    def pull_image(self) -> None:
        if not (self.rt and self.rt.ready):
            return
        if self.image_task and self.image_task.isRunning():
            self.window.toast(tr("An image pull is already running"))
            return
        image = self.settings.image
        runtime = self.runtime
        self.window.log(tr("Pulling image {image}…").format(image=image), "head")
        self.image_status.setText(tr("Pulling “{image}”… this can take a while on the first run.").format(image=image))
        self.image_badge.set(tr("Pulling…"), "amber")
        self.image_badge.show()

        def job(t: Task):
            cmd = runtime.base_cmd() + ["pull", image]
            t.cmd("$ " + " ".join(cmd))
            tail: list[str] = []

            def on_line(line: str) -> None:
                stripped = line.strip()
                if not stripped:
                    return
                tail.append(stripped)
                if len(tail) > 6:
                    tail.pop(0)
                t.write("  " + stripped, "info")
                low = stripped.lower()
                if any(word in low for word in ("downloading", "extracting", "pulling", "verifying", "waiting",
                                                "already exists")):
                    t.message.emit(stripped, "dl")

            rc = t.run_cmd(cmd, on_line=on_line, display=" ".join(cmd))
            if t.cancelled():
                raise RuntimeError(tr("Cancelled"))
            if rc != 0:
                friendly = friendly_docker_error("\n".join(tail))
                raise RuntimeError(friendly if friendly != tr("Docker command failed.") else
                                   (tail[-1] if tail else friendly))
            return runtime_image_available(runtime, image)

        task = Task("image-pull", job)
        task.message.connect(lambda text, level: self._on_pull_message(text) if level == "dl" else None)
        task.succeeded.connect(self._on_image_pulled)
        task.failed.connect(self._on_image_pull_failed)
        self.image_task = task
        self.window.run_task(task)
        self._sync_rt_buttons()

    def _on_pull_message(self, text: str) -> None:
        self.image_status.setText(text)

    def _on_image_pulled(self, available: bool) -> None:
        self.image_task = None
        self.image_available = bool(available)
        self._update_image_status()
        self._sync_rt_buttons()
        self.window.log(tr("Image {image} is ready.").format(image=self.settings.image), "ok")
        self.window.toast(tr("Image pulled"))

    def _on_image_pull_failed(self, error: str) -> None:
        self.image_task = None
        self.image_available = False
        self.image_badge.set(tr("Pull failed"), "red")
        self.image_badge.show()
        self.image_status.setText(error)
        self._sync_rt_buttons()
        self.window.toast(tr("Could not pull the image"))

    # ---------------------------------------------------------------- defaults
    def _on_port_edited(self) -> None:
        value = int(self.port_spin.value())
        if value == self.settings.port:
            return
        self.settings.port = value
        self.settings_changed()
        self.window.toast(tr("Port set to {port} · restart the server to apply").format(port=value))
        self.window.log(tr("REST API port changed to {port}").format(port=value), "info")

    def _on_localhost_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.settings.localhost_only = bool(checked)
        self.settings.save()
        server = self.window.pages.get("server")
        if server is not None and hasattr(server, "toggle_localhost"):
            server.toggle_localhost.set_checked_silent(bool(checked))
            server._update_endpoint_card()
        self._notify_restart(tr("network"))

    def _on_verbose_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.settings.verbose = bool(checked)
        self.settings.save()
        server = self.window.pages.get("server")
        if server is not None and hasattr(server, "toggle_verbose"):
            server.toggle_verbose.set_checked_silent(bool(checked))
        self._notify_restart(tr("logging"))

    def _notify_restart(self, what: str) -> None:
        if self.window.server_status.state in ("running", "starting"):
            self.window.toast(tr("Restart the server to apply {what} settings").format(what=what))

    def settings_changed(self) -> None:
        self.settings.save()
        self.window.settings_changed()
        server = self.window.pages.get("server")
        if server is not None and hasattr(server, "_update_endpoint_card"):
            server._update_endpoint_card()

    def _on_models_dir_edited(self) -> None:
        raw = self.models_edit.text().strip()
        if not raw:
            self.models_edit.setText(self.settings.models_dir)
            return
        new_dir = os.path.abspath(os.path.expanduser(raw))
        if new_dir == self.settings.models_dir:
            self.models_edit.setText(new_dir)
            return
        self.apply_models_dir(new_dir)

    def browse_models_dir(self) -> None:
        start = self.settings.models_dir if Path(self.settings.models_dir).is_dir() else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, tr("Choose the models folder"), start)
        if chosen:
            self.models_edit.setText(chosen)
            if os.path.abspath(chosen) != self.settings.models_dir:
                self.apply_models_dir(os.path.abspath(chosen))

    def apply_models_dir(self, new_dir: str) -> None:
        old_rows = len(self.settings.rows)
        self.settings.models_dir = new_dir
        removed = self.settings.prune_missing(new_dir)
        self.settings.save()
        self.models_edit.setText(new_dir)
        self.window.settings_changed()
        for key in ("server", "library"):
            page = self.window.pages.get(key)
            if page is not None and hasattr(page, "refresh_local_models"):
                page.refresh_local_models()
            elif page is not None and hasattr(page, "refresh"):
                page.refresh(announce=False)
        self.window.toast(tr("Models folder updated"))
        self.window.log(tr("Models folder set to {dir}").format(dir=new_dir), "info")
        if old_rows and removed:
            self.window.log(tr("Removed {n} deployment row(s) whose folders are not in the new folder.").format(
                n=len(removed)), "warn")

    def open_models_dir(self) -> None:
        folder = Path(self.settings.models_dir)
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.window.open_path(str(folder))

    # -------------------------------------------------------------------- data
    def clear_caches(self) -> None:
        removed = 0
        for path in (config.catalog_cache_file(), config.model_details_cache_file()):
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.window.toast(tr("Could not remove {path}: {error}").format(path=path.name, error=exc))
        self.window.toast(tr("Catalog cache cleared") if removed else tr("The catalog cache is already empty"))
        self.window.log(tr("Removed {n} cache file(s)").format(n=removed), "info")

    # ------------------------------------------------------------------- hooks
    def on_show(self) -> None:
        if self.settings.language != self.lang_seg.value():
            pass  # language only changes after restart

    def on_task_finished(self, task: Task, ok: bool) -> None:
        if task.title == "runtime-check" and not ok:
            self.rt_badge.set(tr("Check failed"), "red")
            self.rt_detail.setText(task.error or tr("Could not check the container runtime."))
            self.runtime_task = None
            self._sync_rt_buttons()
        elif task.title == "image-check" and not ok:
            self._on_image_checked(False)
        elif task.title == "image-pull" and not ok:
            # failed signal handler already ran; make sure state is settled
            if self.image_task is task:
                self._on_image_pull_failed(task.error or tr("Image pull failed."))
        if task.title in ("pull:", "catalog-fetch"):
            pass

    def shutdown(self) -> None:
        for task in (self.runtime_task, self.image_task):
            if task is not None and task.isRunning():
                task.cancel()


def runtime_image_available(runtime, image: str) -> bool:
    """Small indirection kept separate so tests can monkeypatch it."""
    try:
        return bool(runtime.image_exists(image))
    except Exception:
        return False
