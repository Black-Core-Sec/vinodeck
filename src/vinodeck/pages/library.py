"""Local library page: models already present in the model directory."""
from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from .. import icons
from ..capabilities import capability_badges
from ..hardware import estimate_memory
from ..i18n import tr
from ..models import (CATEGORIES, LocalModel, quant_tone, remove_model_dir, remove_model_dir_as_root,
                      scan_models)
from ..tasks import Task
from ..theme import to_qcolor
from ..util import human_size, relative_time
from ..widgets import (AppButton, Badge, Card, ConfirmDialog, EmptyState, IconButton, SelectableCard,
                       apply_theme_tree, badge_flow, capability_badges_widget, make_label)
from .base import BasePage, clear_layout, divider, page_header


class LibraryPage(BasePage):
    scrollable = False

    def __init__(self, window):
        super().__init__(window, margins=(28, 22, 28, 24), spacing=16)
        self.models: list[LocalModel] = []
        self.filtered: list[LocalModel] = []
        self.selected_path = ""
        self.card_widgets: list[tuple[SelectableCard, LocalModel]] = []
        self.deleting = False
        self._build()
        self.refresh(announce=False)
        self._sync_selection()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = QWidget()
        header.setObjectName("transparent")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(10)
        title_box, _ = page_header(
            tr("Local library"),
            tr("Models stored in your model folder. Start the server with any of them, or inspect what is taking "
               "up disk space."),
        )
        h_layout.addWidget(title_box, 1)
        self.btn_convert = AppButton(tr("Convert model"), "secondary", "wand",
                                     slot=lambda: self.window.show_page("converter"), icon_size=15)
        h_layout.addWidget(self.btn_convert, 0, Qt.AlignmentFlag.AlignTop)
        self.btn_open_dir = AppButton(tr("Open folder"), "secondary", "folder", slot=self.open_models_dir, icon_size=15)
        h_layout.addWidget(self.btn_open_dir, 0, Qt.AlignmentFlag.AlignTop)
        self.btn_scan = AppButton(tr("Scan"), "primary", "scan", slot=lambda: self.refresh(announce=True),
                                  icon_size=15)
        h_layout.addWidget(self.btn_scan, 0, Qt.AlignmentFlag.AlignTop)
        self.layout_root.addWidget(header)

        # --- stats -----------------------------------------------------------
        stats_card = QFrame()
        stats_card.setProperty("card", True)
        stats_layout = QHBoxLayout(stats_card)
        stats_layout.setContentsMargins(10, 10, 10, 10)
        stats_layout.setSpacing(10)
        self.kpi_count = self._kpi(tr("MODELS"), "0", tr("ready to serve"))
        self.kpi_size = self._kpi(tr("LIBRARY SIZE"), "0 B", tr("on disk"))
        self.kpi_free = self._kpi(tr("DISK FREE"), "—", tr("in the model folder"))
        for tile in (self.kpi_count, self.kpi_size, self.kpi_free):
            stats_layout.addWidget(tile, 1)
        self.layout_root.addWidget(stats_card)

        body = QHBoxLayout()
        body.setSpacing(16)
        self.layout_root.addLayout(body, 1)

        # --- list ------------------------------------------------------------
        list_frame = QFrame()
        list_frame.setProperty("card", True)
        list_layout = QVBoxLayout(list_frame)
        list_layout.setContentsMargins(14, 14, 8, 10)
        list_layout.setSpacing(10)
        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setPlaceholderText(tr("Filter by name or path…"))
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(lambda _t: self.apply_filter())
        tools.addWidget(self.search_input, 1)
        self.cat_combo = QComboBox()
        self.cat_combo.setMinimumWidth(150)
        self.cat_combo.currentIndexChanged.connect(lambda _i: self.apply_filter())
        tools.addWidget(self.cat_combo)
        list_layout.addLayout(tools)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self.rows_host_widget = QWidget()
        self.rows_host_widget.setObjectName("transparent")
        self.rows_layout = QVBoxLayout(self.rows_host_widget)
        self.rows_layout.setContentsMargins(0, 0, 6, 0)
        self.rows_layout.setSpacing(8)
        self.scroll.setWidget(self.rows_host_widget)
        list_layout.addWidget(self.scroll, 1)

        self.empty = EmptyState(
            "box", tr("Your library is empty"),
            tr("Download a ready-to-run OpenVINO model from the Hugging Face catalog, or point the model folder in "
               "Settings to an existing collection. OVMS models contain a graph.pbtxt or OpenVINO IR files."),
        )
        self.empty.add_button(AppButton(tr("Open model catalog"), "primary", "compass",
                                        slot=lambda: self.window.show_page("catalog")))
        self.empty.hide()
        list_layout.addWidget(self.empty, 1)
        body.addWidget(list_frame, 1)

        # --- detail ----------------------------------------------------------
        self.detail_panel = QFrame()
        self.detail_panel.setObjectName("detailPanel")
        self.detail_panel.setFixedWidth(420)
        detail_outer = QVBoxLayout(self.detail_panel)
        detail_outer.setContentsMargins(0, 0, 0, 0)
        detail_scroll = QScrollArea()
        detail_scroll.setWidgetResizable(True)
        detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        detail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        detail_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self.detail_content = QWidget()
        self.detail_content.setObjectName("transparent")
        self.detail_layout = QVBoxLayout(self.detail_content)
        self.detail_layout.setContentsMargins(20, 20, 20, 20)
        self.detail_layout.setSpacing(12)
        detail_scroll.setWidget(self.detail_content)
        detail_outer.addWidget(detail_scroll)
        body.addWidget(self.detail_panel, 0)

    @staticmethod
    def _kpi(caption: str, value: str, sub: str) -> QFrame:
        tile = QFrame()
        tile.setObjectName("kpiCard")
        layout = QHBoxLayout(tile)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(12)
        ring = QLabel("")
        ring.setFixedSize(8, 8)
        ring.setProperty("kpiDot", True)
        layout.addWidget(ring, 0, Qt.AlignmentFlag.AlignTop)
        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        text_box.addWidget(make_label(caption, "kpiLabel"))
        value_label = QLabel(value)
        value_label.setObjectName("kpiValue")
        value_label.setProperty("role", "value")
        value_label.setStyleSheet("font-size: 20px; font-weight: 700;")
        text_box.addWidget(value_label)
        sub_label = QLabel(sub)
        sub_label.setObjectName("faint")
        sub_label.setStyleSheet("font-size: 11px;")
        sub_label.setProperty("role", "sub")
        text_box.addWidget(sub_label)
        layout.addLayout(text_box, 1)
        return tile

    @staticmethod
    def _set_kpi(tile: QFrame, value: str, sub: str | None = None) -> None:
        labels = tile.findChildren(QLabel)
        for label in labels:
            if label.property("role") == "value":
                label.setText(value)
            elif label.property("role") == "sub" and sub is not None:
                label.setText(sub)

    # -------------------------------------------------------------------- data
    def refresh(self, announce: bool = False) -> None:
        self.models = scan_models(self.settings.models_dir)
        total = sum(m.size_bytes for m in self.models)
        free_text = "—"
        free_sub = tr("in the model folder")
        folder = self.settings.models_path
        probe = folder
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            usage = shutil.disk_usage(probe)
            free_text = human_size(usage.free)
            free_sub = tr("of {total} on this disk").format(total=human_size(usage.total))
        except OSError:
            pass
        self._set_kpi(self.kpi_count, str(len(self.models)), tr("ready to serve"))
        self._set_kpi(self.kpi_size, human_size(total) if total else "0 B", tr("in {dir}").format(dir=self.path_label()))
        self._set_kpi(self.kpi_free, free_text, free_sub)

        current_cat = self.cat_combo.currentData() or ""
        self.cat_combo.blockSignals(True)
        self.cat_combo.clear()
        self.cat_combo.addItem(tr("All categories"), "")
        present = {m.category for m in self.models}
        for key, cat in CATEGORIES.items():
            if key in present:
                self.cat_combo.addItem(tr(cat.label), key)
        idx = self.cat_combo.findData(current_cat)
        self.cat_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.cat_combo.blockSignals(False)

        self.apply_filter()
        if announce:
            self.window.toast(tr("{n} model(s) found in the library").format(n=len(self.models)))
            self.window.log(tr("Library scan: {n} model(s), {size} in {dir}").format(
                n=len(self.models), size=human_size(total) if total else "0 B", dir=self.settings.models_dir), "info")
        self._sync_selection()

    def path_label(self) -> str:
        return self.short_path(self.settings.models_dir)

    @staticmethod
    def short_path(path: str) -> str:
        home = str(Path.home())
        return "~" + path[len(home):] if path.startswith(home) else path

    def apply_filter(self) -> None:
        query = self.search_input.text().strip().lower()
        category = self.cat_combo.currentData() or ""
        self.filtered = [
            m for m in self.models
            if (not category or m.category == category)
            and (not query or all(part in f"{m.rel_path} {m.category} {m.quant}".lower() for part in query.split()))
        ]
        self._rebuild_rows()
        has_models = bool(self.models)
        self.scroll.setVisible(has_models)
        self.empty.setVisible(not has_models)

    def _rebuild_rows(self) -> None:
        clear_layout(self.rows_layout)
        self.card_widgets = []
        if not self.filtered and self.models:
            hint = make_label(tr("No models match the filter."), "muted", align=Qt.AlignmentFlag.AlignCenter)
            hint.setContentsMargins(0, 28, 0, 28)
            self.rows_layout.addWidget(hint)
        for model in self.filtered:
            card = self._build_row(model)
            self.rows_layout.addWidget(card)
            self.card_widgets.append((card, model))
        self.rows_layout.addStretch(1)

    def _build_row(self, model: LocalModel) -> SelectableCard:
        p = self.window.palette_obj
        cat = CATEGORIES.get(model.category, CATEGORIES["other"])
        card = SelectableCard()
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(12)

        icon_box = QLabel()
        icon_box.setFixedSize(38, 38)
        icon_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_box.setPixmap(icons.pixmap(cat.icon, p.tone(cat.tone)[0], 18, 1.9))
        icon_box.setStyleSheet(
            f"background: {p.tone(cat.tone)[1]}; border-radius: 10px;")
        layout.addWidget(icon_box, 0, Qt.AlignmentFlag.AlignVCenter)

        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        name = QLabel(model.name)
        name.setStyleSheet("font-weight: 600; font-size: 13px;")
        metrics = QFontMetrics(name.font())
        name.setText(metrics.elidedText(model.name, Qt.TextElideMode.ElideMiddle, 360))
        name.setToolTip(model.rel_path)
        text_box.addWidget(name)
        path = QLabel(model.rel_path)
        path.setObjectName("faint")
        path.setStyleSheet("font-size: 11px;")
        path.setText(QFontMetrics(path.font()).elidedText(model.rel_path, Qt.TextElideMode.ElideMiddle, 360))
        text_box.addWidget(path)
        layout.addLayout(text_box, 1)

        cat_badge = Badge(tr(cat.label), cat.tone)
        layout.addWidget(cat_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        quant_text = model.quant or "—"
        layout.addWidget(Badge(quant_text, quant_tone(quant_text)), 0, Qt.AlignmentFlag.AlignVCenter)
        for label, tone, tip in capability_badges(model.capabilities, include_context=False):
            cap_badge = Badge(label, tone)
            cap_badge.setToolTip(tip)
            layout.addWidget(cap_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        size = QLabel(human_size(model.size_bytes))
        size.setObjectName("mono")
        size.setMinimumWidth(72)
        size.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(size, 0, Qt.AlignmentFlag.AlignVCenter)

        card.clicked.connect(lambda m=model: self.select_model(m.rel_path))
        card.double_clicked.connect(lambda m=model: self.use_in_server(m.rel_path))
        card.set_selected(model.rel_path == self.selected_path)
        return card

    def select_model(self, rel_path: str) -> None:
        self.selected_path = rel_path
        for card, model in self.card_widgets:
            card.set_selected(model.rel_path == rel_path)
        self._render_detail()

    def _sync_selection(self) -> None:
        paths = {m.rel_path for m in self.models}
        if self.selected_path not in paths:
            self.selected_path = self.filtered[0].rel_path if self.filtered else ""
        for card, model in self.card_widgets:
            card.set_selected(model.rel_path == self.selected_path)
        self._render_detail()

    def _selected_model(self) -> LocalModel | None:
        return next((m for m in self.models if m.rel_path == self.selected_path), None)

    # ------------------------------------------------------------------ detail
    def _render_detail(self) -> None:
        model = self._selected_model()
        if model is None:
            self._show_placeholder()
            return
        p = self.window.palette_obj
        cat = CATEGORIES.get(model.category, CATEGORIES["other"])
        clear_layout(self.detail_layout)

        top_badges = [(tr(cat.label), cat.tone, ""), (model.quant or "—", quant_tone(model.quant), "")]
        if model.has_graph:
            top_badges.append((tr("MediaPipe graph"), "teal", ""))
        elif model.xml_count:
            top_badges.append((tr("OpenVINO IR"), "blue", ""))
        self.detail_layout.addWidget(badge_flow(top_badges))

        name = QLabel(model.name)
        name.setWordWrap(True)
        name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        name.setStyleSheet("font-size: 19px; font-weight: 700;")
        self.detail_layout.addWidget(name)

        rel = QLabel(model.rel_path)
        rel.setObjectName("mono")
        rel.setStyleSheet(f"color: {p.muted}; font-size: 11px;")
        rel.setWordWrap(True)
        rel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail_layout.addWidget(rel)
        self.detail_layout.addWidget(divider())

        hw = self.window.hardware_info
        if model.capabilities.has_badges():
            self.detail_layout.addWidget(make_label(tr("CAPABILITIES"), "kpiLabel"))
            self.detail_layout.addWidget(capability_badges_widget(model.capabilities))

        # size box
        size_box = QFrame()
        size_box.setProperty("inset", True)
        size_layout = QVBoxLayout(size_box)
        size_layout.setContentsMargins(13, 11, 13, 11)
        size_layout.setSpacing(4)
        size_layout.addWidget(make_label(tr("SIZE ON DISK"), "kpiLabel"))
        size_layout.addWidget(make_label(human_size(model.size_bytes), "bigMetric"))
        estimated = estimate_memory(model.size_bytes)
        level, text, _kind = hw.fit_for_mode(model.size_bytes, "CPU")
        fit = Badge(tr("{fit} · est. RAM {ram}").format(fit=text, ram=human_size(estimated)),
                    {"fits": "green", "tight": "amber", "too_big": "red"}.get(level, "muted"), wrap=True)
        fit.setToolTip(tr("Estimated from model weights plus 25% runtime overhead; KV cache is not included unless set in OpenVINO options."))
        size_layout.addWidget(fit)
        if hw.gpu.available or hw.vram.known:
            gpu_level, gpu_text, gpu_kind = hw.fit_for_mode(model.size_bytes, "GPU")
            if gpu_kind == "vram":
                gpu_label = tr("{fit} · est. VRAM {vram}").format(fit=gpu_text, vram=human_size(estimated))
            elif gpu_kind == "shared":
                gpu_label = tr("{fit} · shared GPU memory {vram}").format(
                    fit=gpu_text, vram=human_size(estimated))
            else:
                gpu_label = gpu_text
            gpu_fit = Badge(gpu_label, {"fits": "green", "tight": "amber", "too_big": "red"}.get(gpu_level, "muted"),
                            wrap=True)
            gpu_fit.setToolTip(hw.vram_summary())
            size_layout.addWidget(gpu_fit)
        self.detail_layout.addWidget(size_box)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        modified = relative_time(datetime.fromtimestamp(model.modified_ts).isoformat()) \
            if model.modified_ts else "—"
        stats = [
            (tr("API id"), self.settings.row_alias(model.rel_path) or model.api_base_name),
            (tr("OVMS task"), model.task or tr("not supported")),
            (tr("Files"), f"{model.file_count} · {model.xml_count} xml"),
            (tr("Modified"), modified),
        ]
        for idx, (caption, value) in enumerate(stats):
            cell = QVBoxLayout()
            cell.setSpacing(1)
            cell.addWidget(make_label(caption.upper(), "kpiLabel"))
            val = make_label(value)
            val.setStyleSheet("font-weight: 600; font-size: 12px;" +
                              (f" color: {p.amber};" if idx == 1 and not model.task else ""))
            val.setWordWrap(True)
            cell.addWidget(val)
            grid.addLayout(cell, idx // 2, idx % 2)
        self.detail_layout.addLayout(grid)

        if not model.has_graph and model.xml_count == 0:
            note = make_label(tr("OVMS needs a MediaPipe graph.pbtxt or OpenVINO IR files (.xml + .bin) in this folder."),
                              "warnText", wrap=True)
            self.detail_layout.addWidget(note)

        self.detail_layout.addStretch(1)

        in_deployment = any(row["path"] == model.rel_path for row in self.settings.rows)
        if in_deployment:
            btn_use = AppButton(tr("In server deployment"), "secondary", "check",
                                slot=lambda: self.window.show_page("server"), icon_size=15)
        else:
            btn_use = AppButton(tr("Use in server"), "primary", "play",
                                slot=lambda _checked=False, m=model: self.use_in_server(m.rel_path), icon_size=14)
        self.detail_layout.addWidget(btn_use)

        row_buttons = QHBoxLayout()
        row_buttons.setSpacing(8)
        btn_folder = AppButton(tr("Open folder"), "secondary", "folder",
                               slot=lambda _checked=False, p=model.abs_path: self.window.open_path(p), icon_size=14)
        btn_delete = AppButton(tr("Delete"), "danger", "trash", slot=self.delete_selected, icon_size=14)
        row_buttons.addWidget(btn_folder, 1)
        row_buttons.addWidget(btn_delete, 1)
        self.detail_layout.addLayout(row_buttons)

        self.detail_layout.addWidget(divider())
        abs_label = make_label(model.abs_path, "faint", wrap=True, selectable=True)
        abs_label.setStyleSheet("font-size: 10px;")
        self.detail_layout.addWidget(abs_label)

    def _show_placeholder(self) -> None:
        clear_layout(self.detail_layout)
        self.detail_layout.addStretch(1)
        icon = QLabel("◎")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(f"font-size: 34px; color: {self.window.palette_obj.faint};")
        self.detail_layout.addWidget(icon)
        self.detail_layout.addWidget(make_label(tr("No model selected"), "emptyTitle", align=Qt.AlignmentFlag.AlignCenter))
        self.detail_layout.addWidget(make_label(
            tr("Select a model on the left to see its files, memory fit and serving options."),
            "emptyText", wrap=True, align=Qt.AlignmentFlag.AlignCenter))
        self.detail_layout.addStretch(1)

    # ----------------------------------------------------------------- actions
    def open_models_dir(self) -> None:
        folder = self.settings.models_path
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.window.open_path(str(folder))

    def use_in_server(self, rel_path: str) -> None:
        if not any(row["path"] == rel_path for row in self.settings.rows):
            mode = str(self.window.hardware_info.recommended_mode())
            self.settings.add_row(rel_path, mode)
            self.settings.save()
            self.window.pages["server"].refresh_local_models()
            self.window.toast(tr("Added to the server deployment"))
            self.window.log(tr("Added {path} to the deployment ({mode})").format(path=rel_path, mode=mode), "info")
        else:
            self.window.toast(tr("This model is already in the deployment"))
        self.window.show_page("server")

    def delete_selected(self) -> None:
        model = self._selected_model()
        if model is None or self.deleting:
            return
        confirmed = ConfirmDialog.ask(
            self,
            tr("Delete {name}?").format(name=model.name),
            tr("This permanently removes the folder {path} ({size}) from disk. The model can be downloaded again "
               "from the catalog.").format(path=model.abs_path, size=human_size(model.size_bytes)),
            tr("Delete permanently"), danger=True,
        )
        if not confirmed:
            return
        self.deleting = True
        models_dir = self.settings.models_dir
        rel_path = model.rel_path
        runtime = self.runtime
        image = self.settings.image

        def job(t: Task):
            t.head(tr("Deleting {model}").format(model=rel_path))
            target = os.path.join(models_dir, rel_path)
            ok, error = remove_model_dir(models_dir, target)
            if not ok:
                t.warn(tr("Direct delete failed ({error}); trying through the container runtime…").format(error=error))
                ok, error = remove_model_dir_as_root(models_dir, rel_path, runtime, image)
                if not ok:
                    raise RuntimeError(tr("Could not delete {path}: {error}").format(path=rel_path, error=error))
            t.ok(tr("Deleted {path}").format(path=rel_path))
            return rel_path

        task = Task("delete-model", job)
        task.succeeded.connect(self._on_deleted)
        self.window.run_task(task)
        self._render_detail()

    def _on_deleted(self, rel_path: str) -> None:
        self.deleting = False
        self.settings.remove_row(rel_path)
        self.settings.save()
        self.window.toast(tr("Model deleted"))
        self.window.pages["server"].refresh_local_models()
        self.selected_path = ""
        self.refresh(announce=False)
        # Re-render so action buttons return from their disabled "deleting" state.

    def on_task_finished(self, task: Task, ok: bool) -> None:
        if task.title == "delete-model":
            if not ok:
                self.deleting = False
                if task.error != tr("Cancelled"):
                    self.window.toast(tr("Could not delete the model"))
                self._render_detail()
        elif task.title.startswith("pull:") and ok:
            self.refresh(announce=False)

    def on_show(self) -> None:
        self.refresh(announce=False)

    def apply_theme(self, palette) -> None:
        if not hasattr(self, "scroll"):
            return
        self._rebuild_rows()
        self._render_detail()

    def shutdown(self) -> None:
        pass
