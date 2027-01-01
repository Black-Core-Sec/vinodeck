"""Server page: choose local models, accelerator and manage the OVMS container."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QSizePolicy, QVBoxLayout, QWidget)

from .. import config
from ..api_client import chat_completion, probe_models, wait_for_ready
from ..capabilities import capability_text
from ..config import ACCELERATORS
from ..deployment import DeploymentInfo, build_deployment, save_manifest
from ..hardware import device_groups_for, mode_choices
from ..i18n import tr
from ..model_options import normalize_model_options, options_summary, row_options
from ..models import deployment_names_for_rows, sanitize_alias, scan_models, served_name_for
from ..runtime import friendly_docker_error
from ..server_state import ServerStatus
from ..tasks import Task, TaskCenter
from ..util import command_preview, human_size, shorten
from ..widgets import (AppButton, Badge, Card, ConfirmDialog, EmptyState, IconButton, ToggleRow, apply_theme_tree,
                       make_label)
from .base import BasePage, clear_layout, divider, page_header
from .model_options import ModelOptionsDialog

STATUS_TITLES = {
    "running": "Server is running",
    "starting": "Server is starting…",
    "stopped": "Server is stopped",
    "error": "Container error",
    "external": "External OVMS is running",
    "docker_missing": "Docker is not installed",
    "docker_unavailable": "Docker is unavailable",
}


def _hardware_tone(acc) -> str:
    if acc.available:
        return "green"
    if acc.reason in ("other", "hidden"):
        return "amber"
    return "muted"


class LogsDialog(QDialog):
    """Modal viewer for the last lines of the OVMS container log."""

    def __init__(self, parent, runtime, palette):
        super().__init__(parent)
        self.runtime = runtime
        self.setWindowTitle(tr("Container log"))
        self.resize(880, 580)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)
        top = QHBoxLayout()
        title = QLabel(tr("Container log · {name}").format(name=config.CONTAINER_NAME))
        title.setObjectName("cardTitle")
        top.addWidget(title)
        top.addStretch(1)
        layout.addLayout(top)
        self.view = QPlainTextEdit()
        self.view.setObjectName("codeBlock")
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(self.view, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_refresh = AppButton(tr("Refresh"), "secondary", "refresh", slot=self.reload, icon_size=15)
        self.btn_copy = AppButton(tr("Copy"), "secondary", "copy", slot=self.copy, icon_size=15)
        close = AppButton(tr("Close"), "primary", slot=self.accept)
        buttons.addWidget(self.btn_refresh)
        buttons.addWidget(self.btn_copy)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        apply_theme_tree(self, palette)
        self.reload()

    def reload(self) -> None:
        text = self.runtime.logs(config.CONTAINER_NAME, tail=300)
        self.view.setPlainText(text.strip() or tr("The container log is empty."))
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def copy(self) -> None:
        QApplication.clipboard().setText(self.view.toPlainText())


class ServerPage(BasePage):
    def __init__(self, window):
        super().__init__(window)
        self.models = []
        self.hardware = window.hardware_info
        self.status: ServerStatus = window.server_status
        self.deployment: DeploymentInfo | None = self.status.deployment
        self.start_task: Task | None = None
        self.stop_task: Task | None = None
        self.test_task: Task | None = None
        self.rows_host: QVBoxLayout | None = None
        self.row_widgets: list[dict] = []
        self._build()
        self.refresh_local_models()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header, header_layout = page_header(
            tr("Server"),
            tr("Run several local models together on one OpenAI-compatible endpoint."),
        )
        header_row = QHBoxLayout()
        header_row.addWidget(header, 1)
        self.btn_hw_refresh = AppButton(tr("Check hardware"), "ghost", "refresh", slot=self.refresh_hardware,
                                        icon_size=15)
        header_row.addWidget(self.btn_hw_refresh, 0, Qt.AlignmentFlag.AlignTop)
        self.layout_root.addLayout(header_row)

        columns = QHBoxLayout()
        columns.setSpacing(18)
        self.layout_root.addLayout(columns, 1)

        left = QVBoxLayout()
        left.setSpacing(18)
        right = QVBoxLayout()
        right.setSpacing(18)
        columns.addLayout(left, 7)
        columns.addLayout(right, 4)

        # --- deployment card ------------------------------------------------
        self.models_card = Card(
            tr("Models in this deployment"),
            tr("Pick a model and an accelerator for each row. Set a stable API alias to swap models "
               "without updating your clients."),
        )
        self.dirty_badge = Badge(tr("Restart required"), "amber")
        self.dirty_badge.setToolTip(tr("The deployment changed after the server was started. Restart it to apply."))
        self.dirty_badge.hide()
        self.models_card.add_header_widget(self.dirty_badge)
        self.models_card.add_header_widget(IconButton(tr("Rescan local models"), "refresh", self.refresh_local_models))
        left.addWidget(self.models_card)

        self.rows_host = QVBoxLayout()
        self.rows_host.setSpacing(8)
        self.models_card.body.addLayout(self.rows_host)

        self.no_rows_hint = QLabel(tr("No models selected yet. Add one of the local models below."))
        self.no_rows_hint.setObjectName("muted")
        self.no_rows_hint.setWordWrap(True)
        self.models_card.body.addWidget(self.no_rows_hint)

        self.empty_state = EmptyState(
            "box",
            tr("No local models yet"),
            tr("Download a ready-to-run OpenVINO model from the Hugging Face catalog. It will land in your "
               "model library and appear here for serving."),
        )
        self.btn_empty_catalog = AppButton(tr("Open model catalog"), "primary", "compass",
                                           slot=lambda: self.window.show_page("catalog"))
        self.empty_state.add_button(self.btn_empty_catalog)
        self.models_card.body.addWidget(self.empty_state)

        self.add_row_widget = QWidget()
        self.add_row_widget.setObjectName("transparent")
        add_layout = QHBoxLayout(self.add_row_widget)
        add_layout.setContentsMargins(0, 4, 0, 0)
        add_layout.setSpacing(10)
        self.btn_add_model = AppButton(tr("Add model"), "secondary", "plus", slot=self.add_model, icon_size=15)
        add_layout.addWidget(self.btn_add_model)
        self.add_hint = QLabel("")
        self.add_hint.setObjectName("faint")
        add_layout.addWidget(self.add_hint, 1)
        btn_browse = AppButton(tr("Open library"), "ghost", "box", slot=lambda: self.window.show_page("library"),
                               icon_size=15)
        add_layout.addWidget(btn_browse)
        self.models_card.body.addWidget(self.add_row_widget)

        # --- resources card ---------------------------------------------------
        self.resources_card = Card(tr("Resources and accelerators"),
                                   tr("Estimated from file sizes, system RAM and GPU memory. Models are loaded "
                                      "into memory on start."))
        left.addWidget(self.resources_card)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.kpi_ram_value = make_label("—", "kpiValue")
        self.kpi_ram_label = make_label(tr("RAM available: {size}").format(size="—"), "kpiLabel")
        kpi_row.addWidget(self._kpi_tile(tr("SYSTEM RAM"), self.kpi_ram_value, self.kpi_ram_label), 1)
        self.kpi_vram_value = make_label("—", "kpiValue")
        self.kpi_vram_label = make_label(tr("VRAM: {state}").format(state="—"), "kpiLabel")
        self.kpi_vram_tile = self._kpi_tile(tr("GPU VRAM"), self.kpi_vram_value, self.kpi_vram_label)
        kpi_row.addWidget(self.kpi_vram_tile, 1)
        self.kpi_models_value = make_label("0 B", "kpiValue")
        self.kpi_models_label = make_label(tr("Selected models"), "kpiLabel")
        kpi_row.addWidget(self._kpi_tile(tr("MODEL WEIGHTS"), self.kpi_models_value, self.kpi_models_label), 1)
        self.kpi_fit_tile = QFrame()
        self.kpi_fit_tile.setObjectName("kpiCard")
        fit_layout = QVBoxLayout(self.kpi_fit_tile)
        fit_layout.setContentsMargins(14, 12, 14, 12)
        fit_layout.setSpacing(6)
        fit_caption = make_label(tr("MEMORY FIT"), "kpiLabel")
        fit_layout.addWidget(fit_caption)
        self.kpi_fit_badge = Badge("—", "muted")
        fit_layout.addWidget(self.kpi_fit_badge, 0, Qt.AlignmentFlag.AlignLeft)
        fit_layout.addStretch(1)
        kpi_row.addWidget(self.kpi_fit_tile, 1)
        self.resources_card.body.addLayout(kpi_row)
        self.hw_badges_row = QHBoxLayout()
        self.hw_badges_row.setSpacing(8)
        self.resources_card.body.addLayout(self.hw_badges_row)
        self.cpu_badge = Badge("CPU", "teal")
        self.gpu_badge = Badge("GPU", "muted")
        self.npu_badge = Badge("NPU", "muted")
        for badge in (self.cpu_badge, self.gpu_badge, self.npu_badge):
            self.hw_badges_row.addWidget(badge)
        self.hw_badges_row.addStretch(1)
        left.addStretch(1)

        # --- controls card ----------------------------------------------------
        self.controls_card = Card(tr("Server control"))
        right.addWidget(self.controls_card)
        self.ctl_status_title = QLabel(tr("Server is stopped"))
        self.ctl_status_title.setStyleSheet("font-size: 19px; font-weight: 700;")
        self.controls_card.body.addWidget(self.ctl_status_title)
        self.ctl_status_text = QLabel("")
        self.ctl_status_text.setObjectName("muted")
        self.ctl_status_text.setWordWrap(True)
        self.controls_card.body.addWidget(self.ctl_status_text)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.btn_start = AppButton(tr("Start server"), "primary", "play", slot=self.start_server, icon_size=15)
        self.btn_stop = AppButton(tr("Stop"), "stop", "stop", slot=self.stop_server, icon_size=13)
        buttons.addWidget(self.btn_start, 1)
        buttons.addWidget(self.btn_stop, 1)
        self.controls_card.body.addLayout(buttons)

        self.controls_card.body.addWidget(divider())
        self.toggle_localhost = ToggleRow(
            tr("Localhost only"),
            tr("Publish the API on 127.0.0.1. Turn this off if Open WebUI runs in a container."),
            self.settings.localhost_only,
        )
        self.toggle_localhost.toggled.connect(self._on_localhost_toggled)
        self.controls_card.body.addWidget(self.toggle_localhost)
        self.toggle_verbose = ToggleRow(
            tr("Verbose log"),
            tr("Start OVMS with DEBUG log level."),
            self.settings.verbose,
        )
        self.toggle_verbose.toggled.connect(self._on_verbose_toggled)
        self.controls_card.body.addWidget(self.toggle_verbose)
        self.controls_card.body.addWidget(divider())

        diag = QHBoxLayout()
        diag.setSpacing(8)
        self.btn_test = AppButton(tr("Test API"), "secondary", "flask", slot=self.test_api, icon_size=15)
        self.btn_logs = AppButton(tr("Container log"), "secondary", "terminal", slot=self.show_logs, icon_size=15)
        diag.addWidget(self.btn_test, 1)
        diag.addWidget(self.btn_logs, 1)
        self.controls_card.body.addLayout(diag)

        # --- endpoint card ----------------------------------------------------
        self.endpoint_card = Card(tr("Endpoint"))
        right.addWidget(self.endpoint_card)
        inset = QFrame()
        inset.setProperty("inset", True)
        inset_layout = QHBoxLayout(inset)
        inset_layout.setContentsMargins(12, 10, 8, 10)
        inset_layout.setSpacing(8)
        self.endpoint_label = QLabel("")
        self.endpoint_label.setObjectName("endpointUrl")
        self.endpoint_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        inset_layout.addWidget(self.endpoint_label, 1)
        inset_layout.addWidget(Badge("OpenAI API", "teal"))
        self.btn_copy_endpoint = IconButton(tr("Copy endpoint URL"), "copy", self.copy_endpoint)
        inset_layout.addWidget(self.btn_copy_endpoint)
        self.endpoint_card.body.addWidget(inset)

        self.ids_label = make_label(tr("MODEL API IDs"), "sectionLabel")
        self.endpoint_card.body.addWidget(self.ids_label)
        self.chips_host = QWidget()
        self.chips_host.setObjectName("transparent")
        self.chips_layout = QVBoxLayout(self.chips_host)
        self.chips_layout.setContentsMargins(0, 0, 0, 0)
        self.chips_layout.setSpacing(6)
        self.endpoint_card.body.addWidget(self.chips_host)

        self.endpoint_card.body.addWidget(divider())
        self.connect_hint = QLabel("")
        self.connect_hint.setObjectName("muted")
        self.connect_hint.setWordWrap(True)
        self.connect_hint.setTextFormat(Qt.TextFormat.RichText)
        self.connect_hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.endpoint_card.body.addWidget(self.connect_hint)
        right.addStretch(1)

        self._update_endpoint_card()
        self._update_summary()

    @staticmethod
    def _kpi_tile(caption: str, value_label: QLabel, sub_label: QLabel) -> QFrame:
        tile = QFrame()
        tile.setObjectName("kpiCard")
        layout = QVBoxLayout(tile)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        layout.addWidget(make_label(caption, "kpiLabel"))
        layout.addWidget(value_label)
        layout.addWidget(sub_label)
        return tile

    # -------------------------------------------------------------- local data
    def refresh_local_models(self, announce: bool = False) -> None:
        self.models = scan_models(self.settings.models_dir)
        removed = self.settings.prune_missing(self.settings.models_dir)
        if removed:
            self.settings.save()
            self.window.log(tr("Removed missing models from the deployment: {names}").format(names=", ".join(removed)),
                            "warn")
        self._rebuild_rows()
        self._update_summary()
        self._update_endpoint_card()
        if announce:
            self.window.toast(tr("{n} model(s) found in the library").format(n=len(self.models)))

    def refresh_hardware(self) -> None:
        self.hardware = self.window.refresh_hardware_info()
        self._rebuild_rows()
        self._update_summary()
        self.window.toast(tr("Hardware check finished"))

    def _model_by_path(self) -> dict:
        return {m.rel_path: m for m in self.models}

    def _rebuild_rows(self) -> None:
        clear_layout(self.rows_host)
        self.row_widgets = []
        models_by_path = self._model_by_path()
        has_models = bool(self.models)
        has_rows = bool(self.settings.rows) and has_models
        self.empty_state.setVisible(not has_models)
        self.no_rows_hint.setVisible(has_models and not self.settings.rows)
        self.add_row_widget.setVisible(has_models)

        planned = deployment_names_for_rows(self.settings.rows) if self.settings.rows else {}
        for row in list(self.settings.rows):
            widget = self._build_row(row, planned, models_by_path)
            self.rows_host.addWidget(widget["frame"])
            self.row_widgets.append(widget)
        if has_rows:
            self.rows_host.addStretch(1)
        self._update_add_enabled()

    def _build_row(self, row: dict, planned_names: dict, models_by_path: dict) -> dict:
        frame = QFrame()
        frame.setObjectName("rowCard")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(12, 10, 8, 10)
        layout.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(4)
        model_combo = QComboBox()
        model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        model_combo.setMinimumWidth(220)
        selected_model = models_by_path.get(row["path"])
        if selected_model is None:
            model_combo.addItem(tr("{path} (missing)").format(path=row["path"]), row["path"])
        for model in self.models:
            model_combo.addItem(f"{model.rel_path}", model.rel_path)
            idx = model_combo.count() - 1
            tip = f"{model.category_text} · {model.quant} · {human_size(model.size_bytes)}"
            caps_text = capability_text(model.capabilities)
            if caps_text:
                tip += " · " + caps_text
            model_combo.setItemData(idx, tip, Qt.ItemDataRole.ToolTipRole)
        current_index = model_combo.findData(row["path"])
        if current_index >= 0:
            model_combo.setCurrentIndex(current_index)
        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_row.addWidget(model_combo, 1)

        alias_edit = QLineEdit()
        alias_edit.setObjectName("aliasInput")
        alias_edit.setMaxLength(64)
        alias_edit.setFixedWidth(168)
        alias_edit.setText(row.get("alias", ""))
        alias_edit.setPlaceholderText(tr("Alias, auto: {name}").format(name=served_name_for(row["path"])))
        alias_edit.setToolTip(tr("Stable API alias for this model. Leave empty to derive the API id from the folder "
                                 "name. The alias is kept when you swap the model."))
        model_row.addWidget(alias_edit)
        left.addLayout(model_row)
        sublabel = QLabel("")
        sublabel.setObjectName("faint")
        sublabel.setStyleSheet("font-size: 11px;")
        left.addWidget(sublabel)
        layout.addLayout(left, 1)

        # Keep the controls on the first line (same level as the model and alias); only the
        # left column has a second line with the model summary.
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(10)
        accel_combo = QComboBox()
        accel_combo.setMinimumWidth(208)
        for mode, label in mode_choices(self.hardware):
            accel_combo.addItem(label, mode)
        accel_index = accel_combo.findData(row["mode"])
        accel_combo.setCurrentIndex(accel_index if accel_index >= 0 else accel_combo.count() - 1)
        controls.addWidget(accel_combo, 0, Qt.AlignmentFlag.AlignVCenter)

        btn_options = IconButton(tr("OpenVINO options"), "sliders",
                                 slot=lambda _checked=False, p=row["path"]: self.edit_options(p))
        is_llm = selected_model is not None and selected_model.category in ("llm", "vlm")
        btn_options.setToolTip(
            tr("OpenVINO options: MTP, DFlash, KV cache, parsers, MoE offload") if is_llm
            else tr("Generation options are available for LLM and VLM models."))
        controls.addWidget(btn_options, 0, Qt.AlignmentFlag.AlignVCenter)

        btn_remove = IconButton(tr("Remove from deployment"), "trash", slot=lambda: self.remove_row(row["path"]))
        controls.addWidget(btn_remove, 0, Qt.AlignmentFlag.AlignVCenter)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addLayout(controls)
        right.addStretch(1)
        layout.addLayout(right, 0)

        widget = {
            "frame": frame, "row": row, "model_combo": model_combo, "accel_combo": accel_combo,
            "sublabel": sublabel, "planned": planned_names, "options_btn": btn_options,
            "alias_edit": alias_edit, "remove_btn": btn_remove,
        }
        model_combo.currentIndexChanged.connect(lambda _i, w=widget: self._on_model_changed(w))
        accel_combo.currentIndexChanged.connect(lambda _i, w=widget: self._on_mode_changed(w))
        alias_edit.editingFinished.connect(lambda w=widget: self._on_alias_edited(w))
        self._update_row_sublabel(widget)
        return widget

    def _update_row_sublabel(self, widget: dict) -> None:
        row = widget["row"]
        model = self._model_by_path().get(row["path"])
        name = widget["planned"].get(row["path"], "")
        if model is None:
            widget["sublabel"].setText(tr("Folder not found in the model library"))
            widget["sublabel"].setObjectName("errorText")
        else:
            text = tr("{task} · {size} · API id: {name}").format(
                task=model.category_text, size=human_size(model.size_bytes), name=name)
            caps_text = capability_text(model.capabilities)
            if caps_text:
                text = caps_text + " · " + text
            summary = options_summary(row.get("options"))
            if summary:
                text += " · " + summary
            widget["sublabel"].setText(text)
            widget["sublabel"].setToolTip(capability_text(model.capabilities))
            widget["sublabel"].setObjectName("faint")
        widget["sublabel"].style().unpolish(widget["sublabel"])
        widget["sublabel"].style().polish(widget["sublabel"])

    def _on_model_changed(self, widget: dict) -> None:
        combo: QComboBox = widget["model_combo"]
        row = widget["row"]
        new_path = combo.currentData()
        if not new_path or new_path == row["path"]:
            return
        other = next((r for r in self.settings.rows if r is not row and r["path"] == new_path), None)
        if other is not None:
            idx = combo.findData(row["path"])
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)
            self.window.toast(tr("This model is already in the deployment"))
            return
        row["path"] = new_path
        row.pop("options", None)  # options are model-specific (MTP head, draft folder)
        self.settings.save()
        new_model = self._model_by_path().get(new_path)
        is_llm = new_model is not None and new_model.category in ("llm", "vlm")
        if "options_btn" in widget:
            widget["options_btn"].setToolTip(
                tr("OpenVINO options: MTP, DFlash, KV cache, parsers, MoE offload") if is_llm
                else tr("Generation options are available for LLM and VLM models."))
        if "alias_edit" in widget:
            widget["alias_edit"].setPlaceholderText(
                tr("Alias, auto: {name}").format(name=served_name_for(new_path)))
        self._refresh_plan_names()
        self._update_summary()
        self._update_endpoint_card()
        self._update_dirty_badge()

    def _on_mode_changed(self, widget: dict) -> None:
        mode = widget["accel_combo"].currentData()
        if mode and widget["row"]["mode"] != mode:
            widget["row"]["mode"] = mode
            self.settings.save()
            self._update_summary()
            self._update_dirty_badge()

    def _commit_alias(self, widget: dict, *, notify: bool = False) -> bool:
        """Apply the alias field text to its row; returns True when the row changed."""
        row = widget["row"]
        if not any(r is row for r in self.settings.rows):
            return False
        edit: QLineEdit = widget["alias_edit"]
        raw = edit.text()
        alias = sanitize_alias(raw)
        if alias != raw:
            edit.blockSignals(True)
            edit.setText(alias)
            edit.blockSignals(False)
        current = sanitize_alias(row.get("alias", ""))
        if alias == current:
            return False
        if alias and any(r is not row and sanitize_alias(r.get("alias", "")) == alias
                         for r in self.settings.rows):
            edit.blockSignals(True)
            edit.setText(current)
            edit.blockSignals(False)
            if notify:
                self.window.toast(tr("This alias is already used in the deployment"))
            return False
        if alias:
            row["alias"] = alias
        else:
            row.pop("alias", None)
        return True

    def _commit_pending_aliases(self) -> bool:
        """Commit alias fields that were edited but have not emitted editingFinished yet."""
        changed = False
        for widget in self.row_widgets:
            changed = self._commit_alias(widget, notify=True) or changed
        if changed:
            self.settings.save()
            self._refresh_plan_names()
            self._update_endpoint_card()
            self._update_dirty_badge()
        return changed

    def _on_alias_edited(self, widget: dict) -> None:
        if not self._commit_alias(widget, notify=True):
            return
        self.settings.save()
        self._refresh_plan_names()
        self._update_endpoint_card()
        self._update_dirty_badge()
        if self.status.state in ("running", "starting"):
            self.window.toast(tr("Alias saved. Restart the server to apply it to the API."))

    def _refresh_plan_names(self) -> None:
        planned = deployment_names_for_rows(self.settings.rows)
        for widget in self.row_widgets:
            widget["planned"] = planned
            self._update_row_sublabel(widget)

    def _update_add_enabled(self) -> None:
        selected = {row["path"] for row in self.settings.rows}
        unused = [m for m in self.models if m.rel_path not in selected]
        self.btn_add_model.setEnabled(bool(unused))
        if not self.models:
            self.add_hint.setText("")
        elif not unused:
            self.add_hint.setText(tr("All local models are already in the deployment."))
        else:
            self.add_hint.setText(tr("{n} more available in the library").format(n=len(unused)))

    def add_model(self) -> None:
        selected = {row["path"] for row in self.settings.rows}
        unused = [m for m in self.models if m.rel_path not in selected]
        if not unused:
            return
        mode = self.hardware.recommended_mode()
        if mode not in ACCELERATORS:
            mode = "CPU"
        self.settings.add_row(unused[0].rel_path, mode)
        self.settings.save()
        self._rebuild_rows()
        self._update_summary()
        self._update_endpoint_card()
        self._update_dirty_badge()

    def remove_row(self, path: str) -> None:
        self.settings.remove_row(path)
        self.settings.save()
        self._rebuild_rows()
        self._update_summary()
        self._update_endpoint_card()
        self._update_dirty_badge()

    def edit_options(self, path: str) -> None:
        row = next((r for r in self.settings.rows if r["path"] == path), None)
        if row is None:
            return
        model = self._model_by_path().get(path)
        if model is None or model.category not in ("llm", "vlm"):
            self.window.toast(tr("Generation options are available for LLM and VLM models only"))
            return
        dialog = ModelOptionsDialog(
            self, model_path=path, category=model.category, options=row_options(row),
            local_models=[m.rel_path for m in self.models], models_dir=self.settings.models_dir,
            capabilities=model.capabilities,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings.set_row_options(path, dialog.result_options())
            self.settings.save()
            self._rebuild_rows()
            self._update_summary()
            self._update_endpoint_card()
            self._update_dirty_badge()
            self.window.toast(tr("OpenVINO options saved"))

    # ---------------------------------------------------------------- summaries
    def _selected_total(self) -> int:
        by_path = self._model_by_path()
        return sum(by_path[r["path"]].size_bytes for r in self.settings.rows if r["path"] in by_path)

    def _update_summary(self) -> None:
        hw = self.hardware
        self.kpi_ram_value.setText(human_size(hw.ram_total))
        self.kpi_ram_label.setText(tr("Available: {size}").format(size=human_size(hw.ram_available)))
        if hw.vram.shared:
            self.kpi_vram_value.setText(human_size(hw.ram_total))
            self.kpi_vram_label.setText(tr("Shared with system RAM"))
            self.kpi_vram_tile.setToolTip(hw.vram_summary())
        elif hw.vram.dedicated:
            self.kpi_vram_value.setText(human_size(hw.vram.total))
            self.kpi_vram_label.setText(tr("Available: {size}").format(size=human_size(hw.vram.available)))
            self.kpi_vram_tile.setToolTip(hw.vram_summary())
        else:
            self.kpi_vram_value.setText("—")
            self.kpi_vram_label.setText(tr("VRAM: unknown"))
            self.kpi_vram_tile.setToolTip(hw.vram_summary())
        total = self._selected_total()
        self.kpi_models_value.setText(human_size(total) if total else "0 B")
        self.kpi_models_label.setText(tr("{n} selected").format(n=len(self.settings.rows)))
        by_path = self._model_by_path()
        entries: list[tuple[int | None, str, int]] = []
        for row in self.settings.rows:
            model = by_path.get(row["path"])
            if model is None:
                continue
            cache_gb = int(row_options(row).get("cache_size") or 0)
            extra = cache_gb * 1024**3
            entries.append((model.size_bytes, str(row.get("mode", "CPU")), extra))
        level, text = hw.fit_deployment(entries)
        tone = {"fits": "green", "tight": "amber", "too_big": "red"}.get(level, "muted")
        self.kpi_fit_badge.set(text, tone)
        self.kpi_fit_badge.setToolTip(tr("Estimated from model weights plus 25% runtime overhead and the fixed KV cache size from OpenVINO options."))
        self.cpu_badge.set(tr("CPU · {cores} cores").format(cores=hw.cores), "teal")
        self.cpu_badge.setToolTip(hw.cpu_name)
        self.gpu_badge.set(tr("GPU · {status}").format(status=hw.gpu.text()), _hardware_tone(hw.gpu))
        self.gpu_badge.setToolTip(hw.vram_summary())
        self.npu_badge.set(tr("NPU · {status}").format(status=hw.npu.text()), _hardware_tone(hw.npu))
        self.npu_badge.setToolTip(tr("The NPU uses shared system RAM."))
        self._update_dirty_badge()

    def _is_deployment_dirty(self) -> bool:
        deployment = self.status.deployment if self.status else None
        if not deployment or self.status.state not in ("running", "starting"):
            return False
        current = [(r["path"], r["mode"], sanitize_alias(r.get("alias", "")),
                    tuple(sorted(row_options(r).items())))
                   for r in self.settings.rows]
        deployed = [(e.path, e.mode, e.alias, tuple(sorted(normalize_model_options(e.options).items())))
                    for e in deployment.entries]
        return current != deployed

    def _update_dirty_badge(self) -> None:
        dirty = self._is_deployment_dirty()
        self.dirty_badge.setVisible(dirty)
        self._update_controls()

    def _update_endpoint_card(self) -> None:
        port = self.settings.port
        url = f"http://127.0.0.1:{port}{config.API_PREFIX}"
        self.endpoint_label.setText(url)
        container_url = f"http://host.docker.internal:{port}{config.API_PREFIX}"
        if self.settings.localhost_only:
            reach = tr("The API is published on 127.0.0.1 only.")
        else:
            reach = tr("The API is published on all network interfaces (no authentication).")
        hint = (
            f"<div style='line-height: 150%'>"
            f"<b>{tr('Open WebUI')}</b> → {tr('Admin Settings → Connections → OpenAI API')}<br>"
            f"{tr('URL')}: <span style='font-family:JetBrains Mono; color:{self.window.palette_obj.accent}'>{url}</span><br>"
            f"{tr('API key')}: {tr('any text, for example none')}<br>"
            f"<span style='color:{self.window.palette_obj.muted}'>{tr('Open WebUI in Docker: use {container_url} and turn off “Localhost only”.').format(container_url=container_url)}</span><br>"
            f"<span style='color:{self.window.palette_obj.faint}'>{reach}</span></div>"
        )
        self.connect_hint.setText(hint)
        clear_layout(self.chips_layout)
        names: list[tuple[str, str, str]] = []  # (name, tone, tooltip)
        status = self.status
        deployment = status.deployment if status else None
        if deployment and status.state in ("running", "starting") and deployment.entries:
            for entry in deployment.entries:
                ready = entry.name in (status.served_models or [])
                tone = "green" if (status.state == "running" and ready) else "amber"
                names.append((entry.name, tone, f"{entry.path} · {entry.device}"))
        else:
            if status.state == "external" and status.served_models:
                names = [(name, "blue", tr("Served by an external OVMS instance")) for name in status.served_models]
            else:
                planned = deployment_names_for_rows(self.settings.rows)
                names = [(planned[r["path"]], "teal", r["path"]) for r in self.settings.rows]
        self.model_id_buttons: dict[str, IconButton] = {}
        if not names:
            self.chips_layout.addWidget(make_label(tr("No models selected"), "faint"))
        for name, tone, tip in names:
            row_widget = QWidget()
            row_widget.setObjectName("transparent")
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            badge = Badge(name, tone)
            badge.setToolTip(tip)
            badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
            copy_btn = IconButton(
                tr("Copy model ID: {name}").format(name=name), "copy",
                slot=lambda _checked=False, n=name: self.copy_model_id(n), size=24, icon_size=12)
            copy_btn.setProperty("modelIdCopyButton", True)
            copy_btn.apply_theme(self.window.palette_obj)
            row.addWidget(copy_btn, 0, Qt.AlignmentFlag.AlignVCenter)
            self.chips_layout.addWidget(row_widget, 0, Qt.AlignmentFlag.AlignLeft)
            self.model_id_buttons[name] = copy_btn

    def apply_theme(self, palette) -> None:
        # custom children are handled by the window's tree walk; refresh HTML colours here
        if hasattr(self, "connect_hint"):
            self._update_endpoint_card()

    # ------------------------------------------------------------ toggles/save
    def _on_localhost_toggled(self, checked: bool) -> None:
        self.settings.localhost_only = bool(checked)
        self.settings.save()
        self._update_endpoint_card()
        self._update_dirty_badge()
        if self.status.state in ("running", "starting"):
            self.window.toast(tr("Restart the server to apply network settings"))

    def _on_verbose_toggled(self, checked: bool) -> None:
        self.settings.verbose = bool(checked)
        self.settings.save()
        self._update_dirty_badge()
        if self.status.state in ("running", "starting"):
            self.window.toast(tr("Restart the server to apply logging settings"))

    def copy_endpoint(self) -> None:
        self.window.copy_text(self.endpoint_label.text(), tr("Endpoint URL copied"))

    def copy_model_id(self, name: str) -> None:
        self.window.copy_text(name, tr("Model ID copied: {name}").format(name=name))

    # ------------------------------------------------------------ status & sync
    def on_show(self) -> None:
        self.refresh_local_models()
        self.update_status(self.window.server_status)

    def on_status_changed(self, status: ServerStatus) -> None:
        self.status = status
        self.deployment = status.deployment or self.deployment
        self.update_status(status)

    def update_status(self, status: ServerStatus) -> None:
        self.status = status
        if status.deployment:
            self.deployment = status.deployment
        self.ctl_status_title.setText(tr(STATUS_TITLES.get(status.state, status.state)))
        lines = [status.detail] if status.detail else []
        if status.state == "error" and status.error:
            lines.append(status.error)
        if status.state == "external":
            lines.append(tr("Stop the other instance or choose a different port in Settings to manage a container here."))
        self.ctl_status_text.setText("\n".join(line for line in lines if line))
        self._update_controls()
        self._update_endpoint_card()
        self._update_dirty_badge()

    def _update_controls(self) -> None:
        tasks: TaskCenter = self.window.task_center
        start_running = bool(self.start_task and self.start_task.isRunning())
        stop_running = bool(self.stop_task and self.stop_task.isRunning())
        status = self.status
        can_launch = bool(self.settings.rows) and bool(self.models)
        docker_ok = status.state not in ("docker_missing", "docker_unavailable")

        if start_running:
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self.btn_stop.set_kind("stop", tr("Cancel start"), "x")
        else:
            self.btn_stop.set_kind("stop", tr("Stop"), "stop")
            restart = bool(self._is_deployment_dirty() and can_launch and docker_ok and not stop_running)
            label = tr("Restart server") if restart else tr("Start server")
            if self.btn_start.text() != label:
                self.btn_start.set_kind("primary", label, "refresh" if restart else "play")
            self.btn_start.setEnabled(
                restart or (can_launch and docker_ok and not stop_running and status.state in ("stopped", "error")))
            managed = status.state in ("running", "starting", "error")
            self.btn_stop.setEnabled(managed and not stop_running)
            if restart:
                self.btn_start.setToolTip(tr("Restart the server to apply the changed deployment "
                                             "(for example, a new model alias)."))
            elif status.state == "external":
                self.btn_start.setToolTip(tr("Another OVMS instance occupies this port. Stop it or change the port."))
            elif not can_launch:
                self.btn_start.setToolTip(tr("Add at least one local model to start the server."))
            elif not docker_ok:
                self.btn_start.setToolTip(status.error or tr("Docker is not available."))
            else:
                self.btn_start.setToolTip("")
        self.btn_test.setEnabled(bool(status.active) and not start_running)
        self.btn_logs.setEnabled(status.state in ("running", "starting", "error"))

    # ------------------------------------------------------------- start & stop
    def start_server(self) -> None:
        if self.start_task and self.start_task.isRunning():
            return
        if self.status.state == "external":
            ConfirmDialog.info(self, tr("Port is busy"),
                               tr("Another OVMS instance is already answering on port {port}. Stop it or choose "
                                  "another port in Settings.").format(port=self.settings.port))
            return
        self._commit_pending_aliases()
        rows = [dict(r) for r in self.settings.rows]
        if not rows:
            self.window.toast(tr("Add at least one model first"))
            return
        runtime = self.runtime
        settings = self.settings
        image = settings.image
        port = settings.port
        localhost = settings.localhost_only
        verbose = settings.verbose
        models_dir = settings.models_dir
        deploy_dir = str(config.deployment_dir())
        target_url = f"http://127.0.0.1:{port}"
        hw = self.hardware
        runtime_kind = runtime.kind

        def job(t: Task):
            t.head(tr("Starting OVMS server"))
            t.info(tr("Runtime: {runtime} · image: {image}").format(runtime=runtime.display_name, image=image))
            if not runtime.image_exists(image):
                t.info(tr("Image {image} is not available locally; pulling it now…").format(image=image))
                rc = t.run_cmd(runtime.base_cmd() + ["pull", image],
                               on_line=lambda line: t.write("  " + line, "info"))
                if rc != 0:
                    raise RuntimeError(tr("Could not pull the image {image}. Check the image name in Settings and "
                                          "your network connection.").format(image=image))
            else:
                t.info(tr("Using local image {image}").format(image=image))
            ok, message = runtime.remove_container(config.CONTAINER_NAME)
            if not ok:
                raise RuntimeError(tr("Could not remove the previous container: {error}").format(error=message))

            info = build_deployment(rows, models_dir, deploy_dir, runtime, image, log=t.write)
            info.port = port
            info.localhost_only = localhost
            modes = [entry.mode for entry in info.entries]
            devices = hw.devices_for(modes)
            gids = device_groups_for(devices) if runtime_kind != "podman" else []
            if devices:
                t.info(tr("Passing devices to the container: {devices}").format(devices=", ".join(devices)))
            cmd = runtime.server_cmd(name=config.CONTAINER_NAME, image=image, models_dir=models_dir,
                                     deployment_dir=deploy_dir, port=port, localhost_only=localhost,
                                     verbose=verbose, devices=devices, group_gids=gids)
            t.cmd("$ " + command_preview(cmd))
            output: list[str] = []
            rc = t.run_cmd(cmd, on_line=output.append)
            if rc != 0:
                raw = "\n".join(output).strip()
                friendly = friendly_docker_error(raw)
                if raw:
                    for line in raw.splitlines()[-4:]:
                        t.err("  " + line)
                raise RuntimeError(friendly)
            t.info(tr("Container started. Waiting for {n} model(s) to load; the first start can take a few minutes.")
                   .format(n=len(info.names)))

            def running_probe() -> tuple[bool, str]:
                container = runtime.container_info(config.CONTAINER_NAME)
                state = (container or {}).get("State", {})
                if state.get("Running"):
                    return True, ""
                code = state.get("ExitCode", "?")
                return False, tr("Exit code: {code}.").format(code=code)

            outcome = wait_for_ready(target_url, info.names, running_probe, timeout=config.start_timeout(),
                                     cancel_event=t.cancel_event, log=t.write, poll=0.8, progress_every=10.0)
            if outcome.cancelled:
                runtime.remove_container(config.CONTAINER_NAME)
                raise RuntimeError(tr("Server start cancelled."))
            if not outcome.ok:
                logs = runtime.logs(config.CONTAINER_NAME, tail=40)
                interesting = [ln for ln in logs.splitlines() if ln.strip()][-10:]
                for line in interesting:
                    t.write("  " + line.strip(), "err")
                raise RuntimeError(outcome.error or tr("The server did not start."))
            save_manifest(info)
            t.ok(tr("Server is ready at {url}").format(url=target_url + config.API_PREFIX))
            for entry in info.entries:
                t.ok(tr("  {name} · {model} · {device}").format(name=entry.name, model=entry.path, device=entry.device))
            return info

        task = Task("server-start", job)
        task.succeeded.connect(self._on_start_succeeded)
        self.start_task = task
        self.window.run_task(task)
        self._update_controls()

    def _on_start_succeeded(self, info: DeploymentInfo) -> None:
        self.deployment = info
        self.window.toast(tr("Server started · {n} model(s) ready").format(n=len(info.entries)))

    def stop_server(self) -> None:
        if self.start_task and self.start_task.isRunning():
            self.start_task.cancel()
            self.window.log(tr("Cancelling start…"), "warn")
            return
        if self.stop_task and self.stop_task.isRunning():
            return
        runtime = self.runtime

        def job(t: Task):
            t.head(tr("Stopping OVMS server…"))
            ok, message = runtime.remove_container(config.CONTAINER_NAME)
            if not ok:
                raise RuntimeError(tr("Could not stop the container: {error}").format(error=message))
            t.ok(tr("Server stopped."))

        task = Task("server-stop", job)
        self.stop_task = task
        self.window.run_task(task)
        self._update_controls()

    # ------------------------------------------------------------------ test API
    def test_api(self) -> None:
        if self.test_task and self.test_task.isRunning():
            return
        base = self.status.base_url
        deployment = self.status.deployment
        names = list(deployment.names) if deployment and deployment.entries else []
        chat_names = list(deployment.chat_names) if deployment else []

        def job(t: Task):
            t.head(tr("OVMS OpenAI API test"))
            rest_up, ready, ids = probe_models(base, names)
            if not rest_up:
                raise RuntimeError(tr("The server is not listening. Start it or check the container log."))
            if names:
                for name in names:
                    if name in ready:
                        t.ok(tr("✓ {model} is ready").format(model=name))
                    else:
                        t.err(tr("✗ {model} is unavailable").format(model=name))
            elif ids:
                t.ok(tr("Exposed models: {names}").format(names=", ".join(sorted(ids))))
            else:
                t.warn(tr("No models are exposed yet."))
            target = next((name for name in chat_names if name in ready), None)
            if not target:
                t.ok(tr("REST API is reachable. No chat model is ready, so the completion test was skipped."))
                return
            t.info(tr("Sending a chat request to “{name}” (the first one can be slow)…").format(name=target))
            result = chat_completion(
                base, target,
                [{"role": "user", "content": "Reply with one short sentence confirming that the API works."}],
                max_tokens=384, temperature=0.0, stream=False, timeout=(5.0, 300.0),
            )
            answer = result.text.strip() or result.reasoning.strip()
            if not result.text.strip() and result.reasoning.strip():
                answer = tr("(reasoning only)") + " " + answer
            t.ok(tr("✓ Answer in {seconds} s ({tokens} tokens): {answer}").format(
                seconds=f"{result.elapsed:.1f}", tokens=result.completion_tokens or "?",
                answer=shorten(answer, 260)))
            t.ok(tr("The API works. Use {url} in Open WebUI.").format(url=base + config.API_PREFIX))

        self.test_task = Task("api-test", job)
        self.window.run_task(self.test_task)

    def show_logs(self) -> None:
        dialog = LogsDialog(self, self.runtime, self.window.palette_obj)
        dialog.exec()

    # ------------------------------------------------------------------- tasks
    def on_task_finished(self, task: Task, ok: bool) -> None:
        if task.title == "server-start":
            self.start_task = None
            QTimer.singleShot(0, self.window.refresh_status)
        elif task.title == "server-stop":
            self.stop_task = None
            self.window.toast(tr("Server stopped") if ok else tr("Could not stop the server"))
            QTimer.singleShot(0, self.window.refresh_status)
        elif task.title == "api-test":
            self.test_task = None
        self._update_controls()
