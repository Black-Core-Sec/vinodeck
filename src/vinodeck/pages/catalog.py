"""Model catalog page: browse Hugging Face OpenVINO models, inspect sizes and download via OVMS."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QDialog, QFrame, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QStyle, QStyledItemDelegate, QTableView, QVBoxLayout, QWidget)

from .. import config
from ..capabilities import capability_text
from ..hf_catalog import (CatalogError, CatalogModel, cached_detail, fetch_catalog, fetch_model_details,
                          model_supports_pull, normalize_repo_input, read_cached_catalog)
from ..hardware import estimate_memory
from ..i18n import tr
from ..models import (CATEGORIES, TASKS, detect_category, detect_quant, installed_model_ids,
                      is_model_installed, quant_tone)
from ..runtime import friendly_docker_error, is_noise_line, pull_progress_from_line
from ..tasks import Task
from ..theme import to_qcolor
from ..util import command_preview, human_count, human_size, relative_time, shorten
from ..widgets import (AppButton, Badge, Card, EmptyState, IconButton, SegmentedControl, apply_theme_tree,
                       capability_badge_grid, make_label)
from .base import BasePage, clear_layout, divider, page_header

QUANT_FILTERS = ("", "INT4", "INT8", "FP16", "BF16", "FP32", "W8A16", "W4A16", "NF4", "MXFP4")


def row_background_path(rect, first: bool, last: bool, radius: float):
    """Rounded row highlight split across table columns: first column rounds left, last rounds right."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QPainterPath

    r = QRectF(rect.adjusted(0, 3, 0, -3))
    x, y, w, h = r.x(), r.y(), r.width(), r.height()
    path = QPainterPath()
    if first and last:
        path.addRoundedRect(r, radius, radius)
        return path
    if first:
        path.moveTo(x + radius, y)
        path.lineTo(x + w, y)
        path.lineTo(x + w, y + h)
        path.lineTo(x + radius, y + h)
        path.quadTo(x, y + h, x, y + h - radius)
        path.lineTo(x, y + radius)
        path.quadTo(x, y, x + radius, y)
    elif last:
        path.moveTo(x, y)
        path.lineTo(x + w - radius, y)
        path.quadTo(x + w, y, x + w, y + radius)
        path.lineTo(x + w, y + h - radius)
        path.quadTo(x + w, y + h, x + w - radius, y + h)
        path.lineTo(x, y + h)
    else:
        path.addRect(r)
    path.closeSubpath()
    return path


class CatalogTableModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[CatalogModel] = []
        self.headers = [tr("MODEL"), tr("CATEGORY"), tr("PRECISION"), tr("SIZE"), tr("DOWNLOADS"), tr("UPDATED")]

    def set_rows(self, rows: list[CatalogModel]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return self.headers[section]
            if role == Qt.ItemDataRole.TextAlignmentRole:
                if section in (3, 4):
                    return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return None

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        model = self.rows[index.row()]
        col = index.column()
        if role == Qt.ItemDataRole.UserRole:
            return model
        if role == Qt.ItemDataRole.DisplayRole:
            if col == 0:
                return model.name
            if col == 1:
                return model.category_text
            if col == 2:
                return model.quant_title
            if col == 3:
                return human_size(model.size_bytes) if model.size_bytes else "—"
            if col == 4:
                return human_count(model.downloads) if model.downloads else "—"
            if col == 5:
                return relative_time(model.last_modified) if model.last_modified else "—"
        if role == Qt.ItemDataRole.ToolTipRole:
            if col == 0:
                tip = model.id
                if model.installed:
                    tip += f"\n{tr('Already in the local library')}"
                return f"{tip}\n{tr('Click to see details')}"
        return None


class CatalogDelegate(QStyledItemDelegate):
    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(120, 54)

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        p = self.window.palette_obj
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = option.rect
        model: CatalogModel = index.data(Qt.ItemDataRole.UserRole)
        if model is None:
            painter.restore()
            return
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected or hovered:
            first = index.column() == 0
            last = index.column() == index.model().columnCount() - 1
            path = row_background_path(rect, first, last, 9)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(to_qcolor(p.accent_soft if selected else p.surface_alt))
            painter.drawPath(path)
        col = index.column()
        text_color = to_qcolor(p.text)
        muted = to_qcolor(p.muted)
        faint = to_qcolor(p.faint)
        if col == 0:
            name_font = QFont("Inter")
            name_font.setPixelSize(13)
            name_font.setWeight(QFont.Weight.DemiBold)
            fm = QFontMetrics(name_font)
            mark_font = QFont("Inter")
            mark_font.setPixelSize(11)
            mark_font.setWeight(QFont.Weight.DemiBold)
            mark_fm = QFontMetrics(mark_font)
            mark_text = ("✓ " + tr("In library")) if model.installed else ""
            mark_width = (mark_fm.horizontalAdvance(mark_text) + 14) if mark_text else 0
            painter.setFont(name_font)
            painter.setPen(text_color)
            name = fm.elidedText(model.name, Qt.TextElideMode.ElideMiddle, max(60, rect.width() - 26 - mark_width))
            painter.drawText(rect.adjusted(14, 7, -10, -rect.height() // 2),
                             int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), name)
            if mark_text:
                painter.setFont(mark_font)
                painter.setPen(to_qcolor(p.green))
                painter.drawText(rect.adjusted(0, 7, -14, -rect.height() // 2),
                                 int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), mark_text)
            sub_font = QFont("Inter")
            sub_font.setPixelSize(11)
            painter.setFont(sub_font)
            painter.setPen(faint)
            fm2 = QFontMetrics(sub_font)
            sub_text = model.author + ("" if model.official else "  ·  community")
            caps_text = capability_text(model.capabilities, include_context=False)
            if caps_text:
                sub_text += "  ·  " + caps_text
            sub = fm2.elidedText(sub_text, Qt.TextElideMode.ElideRight, rect.width() - 26)
            painter.drawText(rect.adjusted(14, rect.height() // 2 - 1, -10, -5),
                             int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), sub)
        elif col in (1, 2):
            if col == 1:
                badge_text = model.category_text
                tone = CATEGORIES.get(model.category, CATEGORIES["other"]).tone
            else:
                badge_text = model.quant_title
                tone = quant_tone(model.quant)
            self._draw_badge(painter, rect, badge_text, tone, p)
        elif col == 3:
            painter.setFont(option.font)
            painter.setPen(text_color if model.size_bytes else faint)
            text = human_size(model.size_bytes) if model.size_bytes else "—"
            painter.drawText(rect.adjusted(0, 0, -14, 0),
                             int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), text)
        elif col == 4:
            painter.setFont(option.font)
            painter.setPen(muted)
            text = human_count(model.downloads) if model.downloads else "—"
            painter.drawText(rect.adjusted(0, 0, -14, 0),
                             int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), text)
        elif col == 5:
            painter.setFont(option.font)
            painter.setPen(muted)
            text = relative_time(model.last_modified) if model.last_modified else "—"
            painter.drawText(rect.adjusted(12, 0, -8, 0),
                             int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
        painter.restore()

    @staticmethod
    def _draw_badge(painter: QPainter, rect, text: str, tone: str, palette) -> None:
        fg, soft = palette.tone(tone)
        font = QFont("Inter")
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetrics(font)
        width = min(rect.width() - 14, fm.horizontalAdvance(text) + 18)
        height = 22
        x = rect.left() + 10
        y = rect.top() + (rect.height() - height) / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(to_qcolor(soft))
        painter.drawRoundedRect(x, y, width, height, 11, 11)
        painter.setFont(font)
        painter.setPen(to_qcolor(fg))
        shown = fm.elidedText(text, Qt.TextElideMode.ElideRight, int(width - 12))
        painter.drawText(int(x + 9), int(y), int(width - 12), height,
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), shown)


class DownloadCard(QFrame):
    cancel_clicked = Signal()

    def __init__(self, repo_id: str, palette, parent=None):
        super().__init__(parent)
        self.setObjectName("rowCard")
        self.repo_id = repo_id
        self._palette = palette
        layout = QHBoxLayout(self)
        layout.setContentsMargins(13, 10, 8, 10)
        layout.setSpacing(12)
        text_box = QVBoxLayout()
        text_box.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.name_label = QLabel(repo_id)
        self.name_label.setStyleSheet("font-weight: 600;")
        top.addWidget(self.name_label)
        self.pct_label = QLabel("0%")
        self.pct_label.setObjectName("mono")
        self.pct_label.setStyleSheet("font-size: 11px;")
        top.addWidget(self.pct_label)
        top.addStretch(1)
        text_box.addLayout(top)
        self.status_label = QLabel(tr("Preparing download…"))
        self.status_label.setObjectName("faint")
        self.status_label.setStyleSheet("font-size: 11px;")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        text_box.addWidget(self.status_label)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        text_box.addWidget(self.bar)
        layout.addLayout(text_box, 1)
        self.btn_cancel = IconButton(tr("Cancel download"), "x", slot=self.cancel_clicked.emit, size=30, icon_size=14)
        layout.addWidget(self.btn_cancel, 0, Qt.AlignmentFlag.AlignVCenter)

    def apply_theme(self, palette) -> None:
        self._palette = palette

    def set_progress(self, percent: int) -> None:
        self.bar.setValue(max(0, min(100, percent)))
        self.pct_label.setText(f"{max(0, min(100, percent))}%")

    def set_status(self, text: str) -> None:
        metrics = QFontMetrics(self.status_label.font())
        self.status_label.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, 520))

    def set_speed_text(self, text: str) -> None:
        self.set_status(text)


class CustomRepoDialog(QDialog):
    """Ask for an arbitrary Hugging Face repository and an OVMS pull task."""

    def __init__(self, parent=None, initial: str = "", initial_task: str | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("Download from Hugging Face"))
        self.setModal(True)
        self.setMinimumWidth(500)
        self.result_repo = ""
        self.result_task = "text_generation"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        title = QLabel(tr("Custom repository"))
        title.setObjectName("cardTitle")
        layout.addWidget(title)
        hint = QLabel(tr("Paste a model id like OpenVINO/Qwen3-0.6B-int4-ov or a huggingface.co link. "
                         "OVMS will convert and optimise the model while pulling it."))
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.repo_edit = QLineEdit(initial)
        self.repo_edit.setPlaceholderText("OpenVINO/Qwen3-0.6B-int4-ov")
        self.repo_edit.setObjectName("pathInput")
        layout.addWidget(self.repo_edit)
        task_label = make_label(tr("OVMS pull task"), "fieldLabel")
        layout.addWidget(task_label)
        self.task_combo = QComboBox()
        for task_key, task_title in TASKS:
            self.task_combo.addItem(tr(task_title), task_key)
        if initial_task:
            idx = self.task_combo.findData(initial_task)
            if idx >= 0:
                self.task_combo.setCurrentIndex(idx)
        layout.addWidget(self.task_combo)
        self.error_label = QLabel("")
        self.error_label.setObjectName("errorText")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        layout.addWidget(self.error_label)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(AppButton(tr("Cancel"), "secondary", slot=self.reject))
        self.btn = AppButton(tr("Download"), "primary", "download", slot=self._accept, icon_size=15)
        row.addWidget(self.btn)
        layout.addLayout(row)
        self.repo_edit.returnPressed.connect(self._accept)

    def _accept(self) -> None:
        repo = normalize_repo_input(self.repo_edit.text())
        if not repo:
            self.error_label.setText(tr("Enter a repository id in the form owner/name."))
            self.error_label.show()
            return
        self.result_repo = repo
        self.result_task = self.task_combo.currentData() or "text_generation"
        self.accept()


class CatalogPage(BasePage):
    def __init__(self, window):
        super().__init__(window)
        self.all_models: list[CatalogModel] = []
        self.models: list[CatalogModel] = []
        self.source = "official"
        self.stamp = ""
        self.from_cache = False
        self.fetching = False
        self.selected_id = ""
        self.detail_model: CatalogModel | None = None
        self.downloads: dict[str, dict] = {}
        self._pending_details: set[str] = set()
        self._installed: set[str] = set()
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(140)
        self._search_timer.timeout.connect(self.apply_filters)
        self._build()
        self.refresh_catalog(force=False)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = QWidget()
        header.setObjectName("transparent")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(10)
        title_box, _ = page_header(
            tr("Model catalog"),
            tr("Ready-to-run OpenVINO models from Hugging Face. Downloading uses OVMS itself, so files are converted "
               "and optimised on the fly."),
        )
        h_layout.addWidget(title_box, 1)
        self.btn_refresh = AppButton(tr("Refresh"), "secondary", "refresh", slot=lambda: self.refresh_catalog(True),
                                     icon_size=15)
        h_layout.addWidget(self.btn_refresh, 0, Qt.AlignmentFlag.AlignTop)
        self.btn_custom = AppButton(tr("Custom repository"), "secondary", "download", slot=self.custom_repo, icon_size=15)
        h_layout.addWidget(self.btn_custom, 0, Qt.AlignmentFlag.AlignTop)
        self.layout_root.addWidget(header)

        # --- downloads -------------------------------------------------------
        self.downloads_card = Card(tr("Active downloads"),
                                   tr("Pulls run in their own containers via the OVMS image. You can keep browsing."))
        self.downloads_layout = QVBoxLayout()
        self.downloads_layout.setSpacing(8)
        self.downloads_card.body.addLayout(self.downloads_layout)
        self.downloads_card.hide()
        self.layout_root.addWidget(self.downloads_card)

        # --- toolbar ---------------------------------------------------------
        toolbar = QFrame()
        toolbar.setProperty("card", True)
        tb = QVBoxLayout(toolbar)
        tb.setContentsMargins(16, 14, 16, 14)
        tb.setSpacing(12)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        self.source_seg = SegmentedControl([("official", tr("Official OpenVINO")),
                                            ("community", tr("Community"))], "official")
        self.source_seg.changed.connect(self._on_source_changed)
        row1.addWidget(self.source_seg)
        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setPlaceholderText(tr("Search models, for example Qwen, Whisper, embeddings…"))
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(lambda _t: self._search_timer.start())
        row1.addWidget(self.search_input, 1)
        self.quant_combo = QComboBox()
        self.quant_combo.setMinimumWidth(136)
        self.quant_combo.addItem(tr("Any precision"), "")
        for q in QUANT_FILTERS[1:]:
            self.quant_combo.addItem(tr(q), q)
        self.quant_combo.currentIndexChanged.connect(lambda _i: self.apply_filters())
        row1.addWidget(self.quant_combo)
        self.sort_combo = QComboBox()
        self.sort_combo.setMinimumWidth(168)
        for key, label in (("downloads", tr("Most downloaded")), ("likes", tr("Most liked")),
                           ("updated", tr("Recently updated")), ("name", tr("Name A → Z"))):
            self.sort_combo.addItem(label, key)
        self.sort_combo.currentIndexChanged.connect(lambda _i: self.apply_filters())
        row1.addWidget(self.sort_combo)
        tb.addLayout(row1)

        pills = [("", tr("All models"))] + [(k, tr(v.label)) for k, v in CATEGORIES.items() if k != "other"] \
            + [("other", tr("Other"))]
        self.cat_group = QButtonGroup(self)
        self.cat_group.setExclusive(True)
        self.cat_buttons: dict[str, QPushButton] = {}
        for line_index, line in enumerate((pills[:5], pills[5:])):
            row2 = QHBoxLayout()
            row2.setSpacing(6)
            for key, label in line:
                btn = QPushButton(label)
                btn.setCheckable(True)
                btn.setProperty("counterpill", True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _=False, k=key: self._on_category(k))
                self.cat_group.addButton(btn)
                self.cat_buttons[key] = btn
                row2.addWidget(btn)
            row2.addStretch(1)
            if line_index == 1:
                self.result_label = make_label("", "faint")
                row2.addWidget(self.result_label)
            tb.addLayout(row2)
        self.cat_buttons[""].setChecked(True)
        self.layout_root.addWidget(toolbar)

        # --- list + detail ---------------------------------------------------
        body = QHBoxLayout()
        body.setSpacing(16)
        self.layout_root.addLayout(body, 1)

        table_box = QFrame()
        table_box.setProperty("card", True)
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(6, 6, 6, 6)
        table_layout.setSpacing(0)
        self.model = CatalogTableModel(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setItemDelegate(CatalogDelegate(self.window, self.table))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setMouseTracking(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(54)
        self.table.setMinimumHeight(360)
        header_view = self.table.horizontalHeader()
        header_view.setHighlightSections(False)
        header_view.setSectionsClickable(False)
        header_view.setFixedHeight(36)
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in ((1, 140), (2, 90), (3, 84), (4, 96), (5, 98)):
            header_view.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(col, width)
        self.table.selectionModel().currentRowChanged.connect(self._on_row_changed)
        table_layout.addWidget(self.table)

        self.table_empty = EmptyState("search", tr("Nothing found"),
                                      tr("Try another search, category or precision filter."))
        self.table_empty.hide()
        table_layout.addWidget(self.table_empty)
        self.loading_widget = QWidget()
        self.loading_widget.setObjectName("transparent")
        loading_layout = QVBoxLayout(self.loading_widget)
        loading_layout.addStretch(1)
        self.loading_label = make_label(tr("Loading the Hugging Face catalog…"), "muted",
                                        align=Qt.AlignmentFlag.AlignCenter)
        loading_layout.addWidget(self.loading_label)
        loading_layout.addStretch(1)
        self.loading_widget.hide()
        table_layout.addWidget(self.loading_widget)
        body.addWidget(table_box, 1)

        # --- detail panel ----------------------------------------------------
        self.detail_panel = QFrame()
        self.detail_panel.setObjectName("detailPanel")
        self.detail_panel.setFixedWidth(352)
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
        self._show_detail_placeholder()

    # ------------------------------------------------------------------ catalog
    def refresh_catalog(self, force: bool = False) -> None:
        if self.fetching:
            return
        source = self.source
        if not force:
            cached = read_cached_catalog(source)
            if cached:
                models, age = cached
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - age))
                self._set_catalog(models, True, stamp)
                return
            stale = read_cached_catalog(source, allow_stale=True)
            if stale:
                models, age = stale
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - age))
                self._set_catalog(models, True, stamp)
        self.fetching = True
        self.loading_label.setText(tr("Loading the Hugging Face catalog…"))
        if not self.all_models:
            self._show_loading(True)
        self.btn_refresh.setEnabled(False)
        self.window.log(tr("Fetching the {source} catalog from Hugging Face…").format(
            source=tr("official OpenVINO") if source == "official" else tr("community OpenVINO")), "head")

        def job(t: Task):
            return fetch_catalog(source)

        task = Task("catalog-fetch", job)
        task.succeeded.connect(self._on_catalog_loaded)
        task.failed.connect(self._on_catalog_failed)
        self.window.run_task(task)

    def _show_loading(self, show: bool) -> None:
        self.loading_widget.setVisible(show)
        self.table.setVisible(not show)

    def _on_catalog_loaded(self, result) -> None:
        models, from_cache, stamp = result
        self.fetching = False
        self.btn_refresh.setEnabled(True)
        self._show_loading(False)
        self._set_catalog(models, from_cache, stamp)

    def _on_catalog_failed(self, error: str) -> None:
        self.fetching = False
        self.btn_refresh.setEnabled(True)
        self._show_loading(False)
        self.window.toast(tr("Could not load the catalog"))
        if not self.all_models:
            self.loading_label.setText(error)
            self.loading_widget.show()
            self.table.hide()

    def _sync_installed(self) -> None:
        """Re-scan the model folder for downloaded models and flag catalog rows already present."""
        ids = installed_model_ids(self.settings.models_dir)
        self._installed = ids
        for m in self.all_models:
            m.installed = is_model_installed(m.id, ids)

    def _set_catalog(self, models: list[CatalogModel], from_cache: bool, stamp: str) -> None:
        self.all_models = models
        self.stamp = stamp
        self.from_cache = from_cache
        self._sync_installed()
        self.apply_filters()
        self.window.log(
            tr("Catalog loaded: {n} models ({source}{cached}).").format(
                n=len(models), source=tr("official OpenVINO") if self.source == "official" else tr("community OpenVINO"),
                cached=tr(", from cache {stamp}").format(stamp=stamp) if from_cache else ""),
            "ok")
        if self.selected_id:
            self._select_by_id(self.selected_id)

    def _on_source_changed(self, source: str) -> None:
        if source == self.source:
            return
        self.source = source
        self.all_models = []
        self.selected_id = ""
        self._show_detail_placeholder()
        self.refresh_catalog(force=False)

    def _on_category(self, key: str) -> None:
        self._category = key
        self.apply_filters()

    def apply_filters(self) -> None:
        query = self.search_input.text().strip().lower()
        category = getattr(self, "_category", "")
        quant = self.quant_combo.currentData() or ""
        sort_key = self.sort_combo.currentData() or "downloads"

        def matches(m: CatalogModel) -> bool:
            if category and m.category != category:
                return False
            if quant and not m.quant.split(" ")[0] == quant:
                return False
            if query:
                haystack = f"{m.id} {m.name} {m.pipeline} {m.category} {' '.join(m.tags[:12])}".lower()
                if not all(part in haystack for part in query.split()):
                    return False
            return True

        filtered = [m for m in self.all_models if matches(m)]
        if sort_key == "downloads":
            filtered.sort(key=lambda m: (-m.downloads, -m.likes, m.name.lower()))
        elif sort_key == "likes":
            filtered.sort(key=lambda m: (-m.likes, -m.downloads, m.name.lower()))
        elif sort_key == "updated":
            filtered.sort(key=lambda m: m.last_modified or "", reverse=True)
        elif sort_key == "name":
            filtered.sort(key=lambda m: m.name.lower())
        self.models = filtered
        self.model.set_rows(filtered)
        self.table.setVisible(bool(filtered))
        self.table_empty.setVisible(bool(self.all_models) and not filtered and not self.fetching)
        total = len(self.all_models)
        self.result_label.setText(tr("{shown} of {total} models").format(shown=len(filtered), total=total))
        if self.selected_id:
            self._select_by_id(self.selected_id, scroll=False)

    def _select_by_id(self, repo_id: str, scroll: bool = True) -> None:
        for row, m in enumerate(self.models):
            if m.id == repo_id:
                index = self.model.index(row, 0)
                self.table.selectionModel().blockSignals(True)
                self.table.selectRow(row)
                self.table.selectionModel().blockSignals(False)
                if scroll:
                    self.table.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
                # Blocking signals above keeps selection silent; render the detail panel explicitly.
                if self.selected_id != m.id or self.detail_model is None or self.detail_model.id != m.id:
                    self._on_row_changed(index, QModelIndex())
                return
        self.selected_id = ""
        self.detail_model = None
        self._show_detail_placeholder()

    # ------------------------------------------------------------------- detail
    def _on_row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if not current.isValid():
            return
        model: CatalogModel = self.model.data(current, Qt.ItemDataRole.UserRole)
        if model is None:
            return
        self.selected_id = model.id
        self._render_detail(model)
        if model.size_bytes is None:
            cached = cached_detail(model.id)
            if cached is not None:
                size = cached.get("size")
                if isinstance(size, int) and size > 0:
                    model.size_bytes = size
                if bool(cached.get("gated")):
                    model.gated = True
                self._render_detail(model)
            self._request_details(model.id)

    def _request_details(self, repo_id: str) -> None:
        if repo_id in self._pending_details or self.fetching:
            return
        self._pending_details.add(repo_id)
        repo = repo_id

        def job(t: Task):
            return repo, fetch_model_details(repo, use_cache=False)

        task = Task("model-details", job)
        task.succeeded.connect(self._on_details_loaded)
        task.failed.connect(lambda _err, r=repo: self._on_details_failed(r))
        self.window.run_task(task)

    def _on_details_failed(self, repo_id: str) -> None:
        self._pending_details.discard(repo_id)
        if self.selected_id == repo_id and self.detail_model and self.detail_model.id == repo_id:
            self._render_detail(self.detail_model)

    def _on_details_loaded(self, result) -> None:
        repo_id, details = result
        self._pending_details.discard(repo_id)
        size = details.get("size") if isinstance(details, dict) else None
        gated = bool(details.get("gated")) if isinstance(details, dict) else False
        file_caps = details.get("capabilities") if isinstance(details, dict) else None
        for m in self.all_models:
            if m.id == repo_id:
                if isinstance(size, int) and size > 0:
                    m.size_bytes = size
                m.gated = gated
                if isinstance(file_caps, dict):
                    if file_caps.get("mtp"):
                        m.capabilities.mtp = True
                    if file_caps.get("draft") in ("dflash", "eagle3"):
                        m.capabilities.draft = str(file_caps["draft"])
                break
        for m in self.models:
            if m.id == repo_id:
                if isinstance(size, int) and size > 0:
                    m.size_bytes = size
                m.gated = gated
                if isinstance(file_caps, dict):
                    if file_caps.get("mtp"):
                        m.capabilities.mtp = True
                    if file_caps.get("draft") in ("dflash", "eagle3"):
                        m.capabilities.draft = str(file_caps["draft"])
                break
        self.model.layoutChanged.emit()
        if self.selected_id == repo_id and self.detail_model and self.detail_model.id == repo_id:
            if isinstance(size, int) and size > 0:
                self.detail_model.size_bytes = size
            self.detail_model.gated = gated
            if isinstance(file_caps, dict):
                if file_caps.get("mtp"):
                    self.detail_model.capabilities.mtp = True
                if file_caps.get("draft") in ("dflash", "eagle3"):
                    self.detail_model.capabilities.draft = str(file_caps["draft"])
            self._render_detail(self.detail_model)

    def _show_detail_placeholder(self) -> None:
        clear_layout(self.detail_layout)
        self.detail_layout.addStretch(1)
        icon = QLabel("◎")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(f"font-size: 34px; color: {self.window.palette_obj.faint};")
        self.detail_layout.addWidget(icon)
        title = make_label(tr("Select a model"), "emptyTitle", align=Qt.AlignmentFlag.AlignCenter)
        self.detail_layout.addWidget(title)
        text = make_label(tr("Pick a row on the left to see its size, memory fit and download options."),
                          "emptyText", wrap=True, align=Qt.AlignmentFlag.AlignCenter)
        self.detail_layout.addWidget(text)
        self.detail_layout.addStretch(1)

    def _render_detail(self, m: CatalogModel) -> None:
        self.detail_model = m
        p = self.window.palette_obj
        clear_layout(self.detail_layout)

        # header
        top = QHBoxLayout()
        top.setSpacing(8)
        cat = CATEGORIES.get(m.category, CATEGORIES["other"])
        badge = Badge(m.category_text, cat.tone)
        top.addWidget(badge)
        top.addWidget(Badge(m.quant_title, quant_tone(m.quant)))
        if m.official:
            top.addWidget(Badge(tr("Official"), "teal"))
        else:
            top.addWidget(Badge(tr("Community"), "muted"))
        if m.installed:
            top.addWidget(Badge(tr("In library"), "green"))
        top.addStretch(1)
        self.detail_layout.addLayout(top)

        name = QLabel(m.name)
        name.setWordWrap(True)
        name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        name.setStyleSheet("font-size: 19px; font-weight: 700;")
        self.detail_layout.addWidget(name)

        repo_row = QHBoxLayout()
        repo_row.setSpacing(6)
        repo_label = QLabel(m.id)
        repo_label.setObjectName("mono")
        repo_label.setStyleSheet("color: " + p.muted + "; font-size: 11px;")
        repo_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        repo_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        repo_row.addWidget(repo_label, 1)
        btn_copy = IconButton(tr("Copy repository id"), "copy",
                              slot=lambda _checked=False, rid=m.id: self.window.copy_text(
                                  rid, tr("Repository id copied")),
                              size=28, icon_size=14)
        repo_row.addWidget(btn_copy)
        self.detail_layout.addLayout(repo_row)
        self.detail_layout.addWidget(divider())

        hw = self.window.hardware_info
        if m.capabilities.has_badges():
            self.detail_layout.addWidget(make_label(tr("CAPABILITIES"), "kpiLabel"))
            self.detail_layout.addLayout(capability_badge_grid(m.capabilities, columns=3))

        # size + fit
        size_box = QFrame()
        size_box.setProperty("inset", True)
        size_layout = QVBoxLayout(size_box)
        size_layout.setContentsMargins(13, 11, 13, 11)
        size_layout.setSpacing(4)
        self.size_value = make_label("—" if m.size_bytes is None else human_size(m.size_bytes), "bigMetric")
        self.size_caption = make_label(tr("Download size (repository files)"), "kpiLabel")
        size_layout.addWidget(self.size_value)
        size_layout.addWidget(self.size_caption)
        self.fit_badge = Badge(tr("Loading size…") if m.size_bytes is None else "", "muted")
        level, text, _kind = hw.fit_for_mode(m.size_bytes, "CPU")
        if m.size_bytes is None:
            self.fit_badge.set(tr("Computing memory fit…") if m.id in self._pending_details else tr("Size unknown"), "muted")
        else:
            self.fit_badge.set(tr("Est. RAM: {size} · {fit}").format(
                size=human_size(estimate_memory(m.size_bytes)), fit=text),
                {"fits": "green", "tight": "amber", "too_big": "red"}.get(level, "muted"))
        size_layout.addWidget(self.fit_badge, 0, Qt.AlignmentFlag.AlignLeft)
        if m.size_bytes is not None and (hw.gpu.available or hw.vram.known):
            gpu_level, gpu_text, gpu_kind = hw.fit_for_mode(m.size_bytes, "GPU")
            estimated = estimate_memory(m.size_bytes)
            if gpu_kind == "vram":
                gpu_label = tr("Est. VRAM: {size} · {fit}").format(size=human_size(estimated), fit=gpu_text)
            elif gpu_kind == "shared":
                gpu_label = tr("Est. GPU shared: {size} · {fit}").format(size=human_size(estimated), fit=gpu_text)
            else:
                gpu_label = gpu_text
            self.gpu_fit_badge = Badge(gpu_label, {"fits": "green", "tight": "amber", "too_big": "red"}.get(gpu_level, "muted"))
            self.gpu_fit_badge.setToolTip(hw.vram_summary())
            size_layout.addWidget(self.gpu_fit_badge, 0, Qt.AlignmentFlag.AlignLeft)
        self.detail_layout.addWidget(size_box)

        # stats
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        stats = [
            (tr("Downloads"), human_count(m.downloads) if m.downloads else "—"),
            (tr("Likes"), human_count(m.likes) if m.likes else "—"),
            (tr("Updated"), relative_time(m.last_modified) if m.last_modified else "—"),
            (tr("OVMS task"), m.task or tr("not supported")),
        ]
        for idx, (caption, value) in enumerate(stats):
            cell = QVBoxLayout()
            cell.setSpacing(1)
            cell.addWidget(make_label(caption.upper(), "kpiLabel"))
            unsupported = idx == 3 and not m.task
            val = make_label(value)
            val.setStyleSheet("font-weight: 600;" + (f" color: {p.amber};" if unsupported else ""))
            cell.addWidget(val)
            grid.addLayout(cell, idx // 2, idx % 2)
        self.detail_layout.addLayout(grid)

        if m.pipeline:
            self.detail_layout.addWidget(make_label(tr("Pipeline: {pipeline}").format(pipeline=m.pipeline), "faint"))

        tags = [t for t in m.tags if t not in ("openvino", "onnx", "pytorch", "safetensors", "transformers")
                and not t.startswith("base_model:") and len(t) < 42]
        if tags:
            self.detail_layout.addWidget(make_label(tr("TAGS"), "kpiLabel"))
            tag_label = make_label("  ·  ".join(tags[:14]), "faint", wrap=True)
            tag_label.setStyleSheet("font-size: 11px;")
            self.detail_layout.addWidget(tag_label)

        self.detail_layout.addStretch(1)

        if m.gated:
            gate = QLabel(tr("This repository is gated on Hugging Face. Accept its licence on the website and set "
                             "HF_TOKEN in the environment before downloading."))
            gate.setObjectName("warnText")
            gate.setWordWrap(True)
            self.detail_layout.addWidget(gate)

        supported = model_supports_pull(m) and bool(m.task)
        if supported:
            active = m.id in self.downloads
            if active:
                label, kind = tr("Downloading…"), "primary"
            elif m.installed:
                label, kind = tr("Download again"), "secondary"
            else:
                label, kind = tr("Download model"), "primary"
            btn = AppButton(label, kind, "download",
                            slot=lambda _checked=False, rid=m.id, tsk=m.task: self.start_download(
                                rid, tsk, from_catalog=True),
                            icon_size=15)
            btn.setEnabled(not active)
            self.detail_layout.addWidget(btn)
            if m.installed:
                hint_text = tr("This model is already in your local library at {dir}. Serve it from the Server page "
                               "or download a fresh copy.").format(dir=self.settings.models_dir)
            else:
                hint_text = tr("OVMS pulls “{repo}” with task {task} into {dir}.").format(
                    repo=m.id, task=m.task, dir=self.settings.models_dir)
        else:
            disabled = AppButton(tr("Not available for OVMS pull"), "secondary", "download", icon_size=15)
            disabled.setEnabled(False)
            self.detail_layout.addWidget(disabled)
            hint_text = tr("OVMS has no pull task for this pipeline ({pipeline}). Use “Custom repository” to try "
                           "another task anyway.").format(pipeline=m.pipeline or m.category)
        hint = make_label(hint_text, "faint", wrap=True)
        hint.setStyleSheet("font-size: 11px;")
        self.detail_layout.addWidget(hint)

        btn_page = AppButton(tr("Open on Hugging Face"), "secondary", "external",
                             slot=lambda _checked=False, url=m.page_url: self.window.open_url(url), icon_size=14)
        self.detail_layout.addWidget(btn_page)

    # --------------------------------------------------------------- downloads
    def custom_repo(self) -> None:
        initial_task = None
        if self.detail_model and model_supports_pull(self.detail_model):
            initial_task = self.detail_model.task
        dialog = CustomRepoDialog(self, "", initial_task)
        apply_theme_tree(dialog, self.window.palette_obj)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_repo:
            self.start_download(dialog.result_repo, dialog.result_task, from_catalog=False)

    def start_download(self, repo_id: str, task_name: str, *, from_catalog: bool = False) -> None:
        if repo_id in self.downloads:
            self.window.toast(tr("This model is already downloading"))
            return
        runtime = self.runtime
        settings = self.settings
        models_dir = settings.models_dir
        image = settings.image
        container_name = runtime.pull_model_name(repo_id)
        models_dir_path = Path(models_dir)
        try:
            models_dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.window.toast(tr("Cannot create the models folder: {error}").format(error=exc))
            return
        card = DownloadCard(repo_id, self.window.palette_obj)
        card.apply_theme(self.window.palette_obj)
        card.cancel_clicked.connect(lambda r=repo_id: self.cancel_download(r))
        self.downloads_layout.addWidget(card)
        self.downloads_card.show()
        self.window.log(tr("Starting download of {repo} (task {task})").format(repo=repo_id, task=task_name), "head")
        self.window.log(tr("Files are downloaded to {dir} by the OVMS container; the first pull also fetches the "
                           "model image.").format(dir=models_dir), "muted")

        def job(t: Task):
            cmd = runtime.pull_model_cmd(repo_id, task_name, models_dir, image, name=container_name)
            shown = command_preview(cmd)
            status_lines: list[str] = []

            def on_line(line: str) -> None:
                pct, desc = pull_progress_from_line(line)
                if pct is not None:
                    t.set_progress(pct)
                    return
                if desc:
                    # A new file starts its own progress bar; reset it so the previous 100% does not linger.
                    t.set_progress(0)
                    t.write(f"__status__{desc}", "dl")
                    return
                if is_noise_line(line):
                    return
                stripped = line.strip()
                status_lines.append(stripped)
                if len(status_lines) > 8:
                    status_lines.pop(0)
                t.info("  " + stripped)

            rc = t.run_cmd(cmd, on_line=on_line, display=shown)
            if t.cancelled():
                runtime.remove_container(container_name)
                raise RuntimeError(tr("Cancelled"))
            if rc != 0:
                raw = "\n".join(status_lines[-6:])
                friendly = friendly_docker_error(raw)
                if "Docker command failed" in friendly and status_lines:
                    friendly = f"{friendly} {shorten(status_lines[-1], 260)}"
                raise RuntimeError(friendly)
            folder = models_dir_path / repo_id
            if not folder.is_dir():
                # Fall back to a folder whose name matches the repository name.
                candidates = [p for p in models_dir_path.glob(f"*/{repo_id.rsplit('/', 1)[-1]}") if p.is_dir()]
                if not candidates:
                    raise RuntimeError(tr("OVMS finished, but the model folder was not found under {dir}.").format(dir=models_dir))
            return repo_id

        task = Task(f"pull:{repo_id}", job)
        entry = {"task": task, "card": card, "title": repo_id}
        self.downloads[repo_id] = entry
        task.progress.connect(card.set_progress)

        def on_message(text: str, level: str) -> None:
            if level == "dl":
                if text.startswith("__status__"):
                    card.set_status(text[len("__status__"):])
                elif text.endswith("%"):
                    try:
                        card.set_progress(int(text[:-1]))
                    except ValueError:
                        pass
                else:
                    card.set_status(text)

        task.message.connect(on_message)
        task.succeeded.connect(lambda _res, rid=repo_id: self._on_download_done(rid, True, ""))
        task.failed.connect(lambda err, rid=repo_id: self._on_download_done(rid, False, err))
        self.window.run_task(task)
        if self.detail_model and self.detail_model.id == repo_id:
            self._render_detail(self.detail_model)

    def cancel_download(self, repo_id: str) -> None:
        entry = self.downloads.get(repo_id)
        if entry:
            entry["card"].set_status(tr("Cancelling…"))
            entry["card"].btn_cancel.setEnabled(False)
            entry["task"].cancel()

    def _on_download_done(self, repo_id: str, ok: bool, error: str) -> None:
        entry = self.downloads.pop(repo_id, None)
        if entry:
            card = entry["card"]
            self.downloads_layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()
        if not self.downloads:
            self.downloads_card.hide()
        if ok:
            self._sync_installed()
            self.table.viewport().update()
            self.window.toast(tr("Downloaded {repo}").format(repo=repo_id))
            self.window.log(tr("Download finished: {repo}").format(repo=repo_id), "ok")
        else:
            cancelled = error == tr("Cancelled") or tr("Cancelled") in (error or "")
            if cancelled:
                self.window.log(tr("Download cancelled: {repo}").format(repo=repo_id), "warn")
                self.window.toast(tr("Download cancelled"))
            else:
                self.window.log(tr("Download failed: {repo} — {error}").format(repo=repo_id, error=error), "err")
                self.window.toast(tr("Download failed"))
        if self.detail_model and self.detail_model.id == repo_id:
            self._render_detail(self.detail_model)

    # -------------------------------------------------------------------- hooks
    def on_show(self) -> None:
        if self.all_models:
            self._sync_installed()
            self.apply_filters()
            if self.detail_model is not None:
                self._render_detail(self.detail_model)
            self.table.viewport().update()
        elif not self.fetching and not self.loading_widget.isVisible():
            self.refresh_catalog(force=False)

    def apply_theme(self, palette) -> None:
        if not hasattr(self, "table"):
            return
        if self.detail_model:
            self._render_detail(self.detail_model)
        else:
            self._show_detail_placeholder()
        self.table.viewport().update()

    def shutdown(self) -> None:
        for repo_id in list(self.downloads):
            self.cancel_download(repo_id)
