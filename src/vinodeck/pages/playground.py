"""Playground page: chat, embeddings, image generation and speed test against the local OVMS server."""
from __future__ import annotations

import math
import re
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import config
from ..api_client import (ChatResult, ImageResult, SpeedReport, SpeedSample, chat_completion, cosine_similarity,
                          embed, generate_image, vector_preview)
from ..i18n import tr
from ..model_options import normalize_model_options
from ..models import detect_category
from ..server_state import ServerStatus
from ..tasks import Task
from ..util import human_count
from ..widgets import (AppButton, Badge, Card, EmptyState, IconButton, SegmentedControl, make_label)
from .base import BasePage, clear_layout, page_header

DEFAULT_CHAT_MODELS_HINT = "qwen"
SUGGESTIONS = (
    "Explain OpenVINO in two short sentences.",
    "Write a haiku about running AI at the edge.",
    "What can I do with a local OpenAI-compatible server?",
)
IMAGE_SIZES = ("auto", "512x512", "768x768", "1024x1024", "1024x576", "576x1024", "768x512", "512x768")


def classify_models(deployment, served_models, state: str):
    """Split deployed/served models into (chat, embeddings, image) lists of (api id, label)."""
    chat: list[tuple[str, str]] = []
    emb: list[tuple[str, str]] = []
    img: list[tuple[str, str]] = []
    if deployment and deployment.entries and state in ("running", "starting"):
        ready = set(served_models or [])
        for entry in deployment.entries:
            mark = "" if (not ready or entry.name in ready) else "  ·  loading"
            label = f"{entry.name}{mark}"
            if entry.category in ("llm", "vlm"):
                chat.append((entry.name, label))
            elif entry.category == "embed":
                emb.append((entry.name, label))
            elif entry.category == "image":
                img.append((entry.name, label))
    if not chat and not emb and not img:
        for name in served_models or []:
            cat = detect_category(name)
            if cat == "embed":
                emb.append((name, name))
            elif cat == "image":
                img.append((name, name))
            else:
                chat.append((name, name))
        if not chat and not emb and not img:
            chat = [(n, n) for n in (served_models or [])]
    return chat, emb, img


class AssistantMessage(QFrame):
    """One streamed assistant reply: collapsible reasoning, answer text, metadata and copy button."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("rowCard")
        self.setMaximumWidth(780)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.raw_text = ""
        self.raw_reasoning = ""
        self.finished = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 12, 12)
        layout.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(6)
        self.role_label = QLabel(tr("Assistant"))
        self.role_label.setStyleSheet("font-weight: 700; font-size: 12px;")
        head.addWidget(self.role_label)
        self.model_label = QLabel("")
        self.model_label.setObjectName("faint")
        self.model_label.setStyleSheet("font-size: 11px;")
        head.addWidget(self.model_label)
        head.addStretch(1)
        self.btn_copy = IconButton(tr("Copy answer"), "copy", self._copy, size=26, icon_size=13)
        self.btn_copy.hide()
        head.addWidget(self.btn_copy)
        layout.addLayout(head)

        self.reasoning_box = QWidget()
        self.reasoning_box.setObjectName("transparent")
        reasoning_layout = QVBoxLayout(self.reasoning_box)
        reasoning_layout.setContentsMargins(0, 0, 0, 0)
        reasoning_layout.setSpacing(4)
        self.btn_reasoning = AppButton(tr("Reasoning"), "ghost", "chevron-down", slot=self._toggle_reasoning,
                                       checkable=True, icon_size=13)
        self.btn_reasoning.setChecked(True)
        self.btn_reasoning.setStyleSheet("padding: 3px 6px; font-size: 12px;")
        self.btn_reasoning.setToolTip(tr("Show or hide the model's reasoning"))
        reasoning_layout.addWidget(self.btn_reasoning, 0, Qt.AlignmentFlag.AlignLeft)
        self.reasoning_label = QLabel("")
        self.reasoning_label.setObjectName("chatReasoning")
        self.reasoning_label.setWordWrap(True)
        self.reasoning_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reasoning_label.setStyleSheet(
            "padding: 8px 10px; border-left: 2px solid rgba(145, 166, 183, 0.35); font-size: 12px;")
        reasoning_layout.addWidget(self.reasoning_label)
        self.reasoning_box.hide()
        layout.addWidget(self.reasoning_box)

        self.content_label = QLabel("")
        self.content_label.setObjectName("chatAssistant")
        self.content_label.setWordWrap(True)
        self.content_label.setTextFormat(Qt.TextFormat.PlainText)
        self.content_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.content_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        layout.addWidget(self.content_label)

        self.meta_label = QLabel("")
        self.meta_label.setObjectName("faint")
        self.meta_label.setStyleSheet("font-size: 11px;")
        layout.addWidget(self.meta_label)

    def apply_theme(self, palette) -> None:
        """Colours come from the global stylesheet; nothing to repaint manually."""
        self.update()

    def set_model(self, name: str) -> None:
        self.model_label.setText(name)

    def _toggle_reasoning(self) -> None:
        expanded = self.btn_reasoning.isChecked()
        self.reasoning_label.setVisible(expanded and bool(self.raw_reasoning))
        self.btn_reasoning.set_kind("ghost", icon_name="chevron-up" if expanded else "chevron-down")

    def append_reasoning(self, text: str) -> None:
        self.raw_reasoning += text
        self.reasoning_label.setText(self.raw_reasoning)
        self.reasoning_box.show()
        self.reasoning_label.setVisible(self.btn_reasoning.isChecked())

    def append_text(self, text: str) -> None:
        if not self.raw_text:
            self.content_label.setStyleSheet("")  # restore the bubble look once real text arrives
        self.raw_text += text
        self.content_label.setText(self.raw_text)

    def set_waiting(self, text: str) -> None:
        self.content_label.setText(text)
        self.content_label.setStyleSheet("background: transparent; border: none; color: gray; padding: 2px 0;")

    def collapse_reasoning(self) -> None:
        if self.raw_reasoning and self.btn_reasoning.isChecked():
            self.btn_reasoning.setChecked(False)
            self.reasoning_label.hide()
            self.btn_reasoning.set_kind("ghost", icon_name="chevron-down")

    def finish(self, meta: str) -> None:
        self.finished = True
        self.meta_label.setText(meta)
        self.btn_copy.setVisible(bool(self.raw_text))

    def _copy(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.raw_text)


class PlaygroundPage(BasePage):
    scrollable = False
    chat_delta = Signal(str)
    chat_reasoning = Signal(str)
    speed_progress = Signal(int, int)

    def __init__(self, window):
        super().__init__(window, margins=(28, 22, 28, 22), spacing=14)
        self.mode = "chat"
        self.chat_models: list[tuple[str, str]] = []   # (api id, label)
        self.embed_models: list[tuple[str, str]] = []
        self.image_models: list[tuple[str, str]] = []
        self.history: list[dict] = []
        self.chat_task: Task | None = None
        self.embed_task: Task | None = None
        self.speed_task: Task | None = None
        self.image_task: Task | None = None
        self._active_bubble: AssistantMessage | None = None
        self._active_response = None
        self._active_speed_response = None
        self._active_image_response = None
        self._stopping = False
        self._speed_run_index = 0
        self._speed_run_total = 0
        self._last_image_bytes: bytes | None = None
        self._last_image_pixmap: QPixmap | None = None
        self._last_image_model = ""
        self._chat_scroll_pending = False
        self._online = False
        self._status: ServerStatus = window.server_status
        self.chat_delta.connect(self._on_delta)
        self.chat_reasoning.connect(self._on_reasoning)
        self.speed_progress.connect(self._on_speed_progress)
        self._build()
        self._refresh_models()
        self._apply_status(self._status)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = QWidget()
        header.setObjectName("transparent")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(10)
        title_box, _ = page_header(
            tr("Playground"),
            tr("Talk to a model served by OVMS, compare embeddings, generate images and measure generation speed. "
               "Requests go straight to your local OpenAI-compatible endpoint."),
        )
        h_layout.addWidget(title_box, 1)
        self.server_badge = Badge(tr("Server stopped"), "muted")
        h_layout.addWidget(self.server_badge, 0, Qt.AlignmentFlag.AlignTop)
        self.endpoint_label = make_label("", "mono")
        self.endpoint_label.setStyleSheet("font-size: 11px; padding-top: 6px;")
        h_layout.addWidget(self.endpoint_label, 0, Qt.AlignmentFlag.AlignTop)
        self.layout_root.addWidget(header)

        self.stack = QStackedWidget()
        self.layout_root.addWidget(self.stack, 1)

        # --- offline state ---------------------------------------------------
        offline_frame = QFrame()
        offline_frame.setProperty("card", True)
        offline_layout = QVBoxLayout(offline_frame)
        offline_layout.setContentsMargins(20, 20, 20, 20)
        self.offline_state = EmptyState(
            "flask", tr("The server is not running"),
            tr("Start the OVMS container from the Server page, then come back here to chat with a model or compare "
               "embeddings."),
        )
        self.offline_state.add_button(AppButton(tr("Go to Server"), "primary", "server",
                                                slot=lambda: self.window.show_page("server"), icon_size=15))
        offline_layout.addWidget(self.offline_state)
        self.stack.addWidget(offline_frame)

        # --- workspace -------------------------------------------------------
        workspace = QWidget()
        workspace.setObjectName("transparent")
        ws_layout = QVBoxLayout(workspace)
        ws_layout.setContentsMargins(0, 0, 0, 0)
        ws_layout.setSpacing(12)

        controls = QFrame()
        controls.setProperty("card", True)
        ctl_outer = QVBoxLayout(controls)
        ctl_outer.setContentsMargins(12, 10, 12, 10)
        ctl_outer.setSpacing(8)
        ctl = QHBoxLayout()
        ctl.setContentsMargins(0, 0, 0, 0)
        ctl.setSpacing(10)
        self.mode_seg = SegmentedControl([("chat", tr("Chat")), ("embed", tr("Embeddings")),
                                          ("speed", tr("Speed")), ("image", tr("Images"))], "chat")
        self.mode_seg.changed.connect(self._on_mode_changed)
        ctl.addWidget(self.mode_seg)

        self.chat_model_combo = QComboBox()
        self.chat_model_combo.setMinimumWidth(230)
        self.chat_model_combo.currentIndexChanged.connect(lambda _i: self._on_chat_model_changed())
        ctl.addWidget(self.chat_model_combo, 1)

        self.embed_model_combo = QComboBox()
        self.embed_model_combo.setMinimumWidth(230)
        self.embed_model_combo.hide()
        ctl.addWidget(self.embed_model_combo, 1)

        self.image_model_combo = QComboBox()
        self.image_model_combo.setMinimumWidth(230)
        self.image_model_combo.hide()
        ctl.addWidget(self.image_model_combo, 1)

        self.chat_params = QWidget()
        self.chat_params.setObjectName("transparent")
        params = QHBoxLayout(self.chat_params)
        params.setContentsMargins(0, 0, 0, 0)
        params.setSpacing(6)
        temp_label = make_label(tr("Temperature"), "fieldLabel")
        params.addWidget(temp_label)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.1)
        self.temp_spin.setDecimals(1)
        self.temp_spin.setValue(0.7)
        self.temp_spin.setFixedWidth(74)
        self.temp_spin.setToolTip(tr("Higher values make replies more varied; 0 is deterministic."))
        params.addWidget(self.temp_spin)
        tokens_label = make_label(tr("Max tokens"), "fieldLabel")
        params.addWidget(tokens_label)
        self.tokens_spin = QSpinBox()
        self.tokens_spin.setRange(64, 32768)
        self.tokens_spin.setSingleStep(128)
        self.tokens_spin.setValue(1024)
        self.tokens_spin.setFixedWidth(92)
        self.tokens_spin.setToolTip(tr("Upper bound for the reply length, including reasoning tokens."))
        params.addWidget(self.tokens_spin)
        ctl.addWidget(self.chat_params)

        self.btn_clear = AppButton(tr("Clear"), "ghost", "trash", slot=self.clear_conversation, icon_size=14)
        ctl.addWidget(self.btn_clear)
        ctl_outer.addLayout(ctl)

        # speculative decoding request options (MTP / DFlash / EAGLE3)
        self.spec_row = QWidget()
        self.spec_row.setObjectName("transparent")
        spec_layout = QHBoxLayout(self.spec_row)
        spec_layout.setContentsMargins(0, 0, 0, 0)
        spec_layout.setSpacing(6)
        spec_layout.addWidget(make_label(tr("Speculative decoding"), "fieldLabel"))
        spec_layout.addWidget(make_label(tr("Draft tokens"), "fieldLabel"))
        self.assist_spin = QSpinBox()
        self.assist_spin.setRange(0, 32)
        self.assist_spin.setValue(0)
        self.assist_spin.setSpecialValueText(tr("OVMS default"))
        self.assist_spin.setFixedWidth(120)
        self.assist_spin.setToolTip(tr("num_assistant_tokens: how many draft tokens MTP, DFlash or EAGLE3 propose "
                                       "per step. 0 leaves the server default (5 when speculative decoding is active)."))
        spec_layout.addWidget(self.assist_spin)
        self.btn_tree = AppButton(tr("Tree drafting (EAGLE3)"), "toggle", "git-branch", checkable=True, icon_size=13)
        self.btn_tree.setToolTip(tr("EAGLE3 tree drafting: expand several candidate branches per step and verify "
                                    "them together."))
        self.btn_tree.toggled.connect(lambda _checked=False: self._update_tree_controls())
        spec_layout.addWidget(self.btn_tree)
        self.tree_box = QWidget()
        self.tree_box.setObjectName("transparent")
        tree_layout = QHBoxLayout(self.tree_box)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        tree_layout.setSpacing(4)
        tree_layout.addWidget(make_label(tr("Branch"), "fieldLabel"))
        self.branch_spin = QSpinBox()
        self.branch_spin.setRange(2, 16)
        self.branch_spin.setValue(4)
        self.branch_spin.setFixedWidth(70)
        self.branch_spin.setToolTip(tr("branching_factor: top-k expansions at each tree layer."))
        tree_layout.addWidget(self.branch_spin)
        tree_layout.addWidget(make_label(tr("Depth"), "fieldLabel"))
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(1, 8)
        self.depth_spin.setValue(2)
        self.depth_spin.setFixedWidth(70)
        self.depth_spin.setToolTip(tr("tree_depth: number of draft head iterations."))
        tree_layout.addWidget(self.depth_spin)
        self.tree_box.setVisible(False)
        spec_layout.addWidget(self.tree_box)
        self.model_spec_label = make_label("", "faint")
        self.model_spec_label.setStyleSheet("font-size: 11px;")
        self.model_spec_label.hide()
        spec_layout.addWidget(self.model_spec_label)
        spec_layout.addStretch(1)
        ctl_outer.addWidget(self.spec_row)
        ws_layout.addWidget(controls)

        # --- chat page -------------------------------------------------------
        self.chat_page = QWidget()
        self.chat_page.setObjectName("transparent")
        chat_layout = QVBoxLayout(self.chat_page)
        chat_layout.setContentsMargins(0, 0, 0, 0)
        chat_layout.setSpacing(10)

        chat_frame = QFrame()
        chat_frame.setProperty("card", True)
        chat_frame_layout = QVBoxLayout(chat_frame)
        chat_frame_layout.setContentsMargins(6, 6, 6, 6)
        chat_frame_layout.setSpacing(0)
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self.chat_content = QWidget()
        self.chat_content.setObjectName("transparent")
        self.messages_layout = QVBoxLayout(self.chat_content)
        self.messages_layout.setContentsMargins(16, 16, 16, 16)
        self.messages_layout.setSpacing(12)
        self.messages_layout.addStretch(1)
        self.chat_scroll.setWidget(self.chat_content)
        chat_frame_layout.addWidget(self.chat_scroll)
        chat_layout.addWidget(chat_frame, 1)

        # welcome placeholder
        self.welcome = QWidget()
        self.welcome.setObjectName("transparent")
        welcome_layout = QVBoxLayout(self.welcome)
        welcome_layout.setContentsMargins(20, 20, 20, 20)
        welcome_layout.setSpacing(10)
        welcome_layout.addStretch(1)
        welcome_icon = QLabel("✦")
        welcome_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_icon.setStyleSheet(f"font-size: 30px; color: {self.window.palette_obj.accent};")
        welcome_layout.addWidget(welcome_icon)
        welcome_title = make_label(tr("Start a conversation"), "emptyTitle", align=Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(welcome_title)
        self.welcome_text = make_label("", "emptyText", wrap=True, align=Qt.AlignmentFlag.AlignCenter)
        self.welcome_text.setMaximumWidth(520)
        welcome_layout.addWidget(self.welcome_text, 0, Qt.AlignmentFlag.AlignHCenter)
        self.suggestion_buttons: list[AppButton] = []
        for text in SUGGESTIONS:
            btn = AppButton(tr(text), "secondary", "message", slot=lambda _=False, t=text: self.use_suggestion(t),
                            icon_size=14)
            btn.setStyleSheet("text-align: left;")
            self.suggestion_buttons.append(btn)
            welcome_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
        welcome_layout.addStretch(1)
        self.messages_layout.insertWidget(0, self.welcome)

        # composer
        composer = QFrame()
        composer.setObjectName("rowCard")
        comp = QHBoxLayout(composer)
        comp.setContentsMargins(10, 10, 10, 10)
        comp.setSpacing(8)
        self.chat_input = QPlainTextEdit()
        self.chat_input.setObjectName("chatInput")
        self.chat_input.setPlaceholderText(tr("Write a message…  Enter sends, Shift+Enter adds a new line"))
        self.chat_input.setFixedHeight(70)
        self.chat_input.installEventFilter(self)
        comp.addWidget(self.chat_input, 1)
        btn_col = QVBoxLayout()
        btn_col.setSpacing(6)
        self.btn_send = AppButton(tr("Send"), "primary", "send", slot=self.send_message, icon_size=14)
        self.btn_stop = AppButton(tr("Stop"), "stop", "stop", slot=self.stop_generation, icon_size=12)
        self.btn_stop.hide()
        btn_col.addWidget(self.btn_send)
        btn_col.addWidget(self.btn_stop)
        btn_col.addStretch(1)
        comp.addLayout(btn_col)
        chat_layout.addWidget(composer)
        self.chat_hint = make_label(
            tr("Replies stream token by token. Reasoning models may think silently for a while before the answer."),
            "faint")
        self.chat_hint.setStyleSheet("font-size: 11px;")
        chat_layout.addWidget(self.chat_hint)
        ws_layout.addWidget(self.chat_page, 1)

        # --- embeddings page -------------------------------------------------
        self.embed_page = QScrollArea()
        self.embed_page.setWidgetResizable(True)
        self.embed_page.setFrameShape(QFrame.Shape.NoFrame)
        self.embed_page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.embed_page.setStyleSheet("QScrollArea { background: transparent; }")
        embed_content = QWidget()
        embed_content.setObjectName("transparent")
        embed_layout = QVBoxLayout(embed_content)
        embed_layout.setContentsMargins(0, 0, 6, 0)
        embed_layout.setSpacing(12)

        inputs_row = QHBoxLayout()
        inputs_row.setSpacing(12)
        self.text_a = QPlainTextEdit("A cat is sleeping on a warm laptop keyboard.")
        self.text_b = QPlainTextEdit("A feline is resting on a computer that is turned on.")
        for idx, (caption, edit) in enumerate(((tr("TEXT A"), self.text_a), (tr("TEXT B"), self.text_b))):
            box = QFrame()
            box.setProperty("card", True)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(14, 12, 14, 12)
            box_layout.setSpacing(6)
            box_layout.addWidget(make_label(caption, "kpiLabel"))
            edit.setMinimumHeight(104)
            edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            edit.setPlaceholderText(tr("Paste or type a text to embed…"))
            box_layout.addWidget(edit)
            inputs_row.addWidget(box, 1)
        embed_layout.addLayout(inputs_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.btn_embed = AppButton(tr("Compute similarity"), "primary", "vector", slot=self.run_embeddings, icon_size=15)
        action_row.addWidget(self.btn_embed)
        self.embed_hint = make_label("", "faint")
        self.embed_hint.setStyleSheet("font-size: 11px;")
        action_row.addWidget(self.embed_hint, 1)
        embed_layout.addLayout(action_row)

        self.embed_result_card = QFrame()
        self.embed_result_card.setProperty("card", True)
        res_layout = QVBoxLayout(self.embed_result_card)
        res_layout.setContentsMargins(20, 18, 20, 18)
        res_layout.setSpacing(12)
        res_layout.addWidget(make_label(tr("SEMANTIC SIMILARITY"), "kpiLabel"))
        sim_row = QHBoxLayout()
        sim_row.setSpacing(14)
        self.sim_value = make_label("0.000", "bigMetric")
        self.sim_value.setStyleSheet("font-size: 34px; font-weight: 700;")
        sim_row.addWidget(self.sim_value)
        sim_col = QVBoxLayout()
        sim_col.setSpacing(4)
        self.sim_badge = Badge("", "muted")
        sim_col.addWidget(self.sim_badge, 0, Qt.AlignmentFlag.AlignLeft)
        self.sim_explain = make_label("", "muted", wrap=True)
        self.sim_explain.setStyleSheet("font-size: 12px;")
        sim_col.addWidget(self.sim_explain)
        sim_row.addLayout(sim_col, 1)
        res_layout.addLayout(sim_row)
        self.embed_vectors_label = make_label("", "mono", wrap=True, selectable=True)
        self.embed_vectors_label.setStyleSheet("font-size: 11px;")
        res_layout.addWidget(self.embed_vectors_label)
        self.embed_result_card.hide()
        embed_layout.addWidget(self.embed_result_card)

        self.embed_empty = EmptyState(
            "vector", tr("Compare meanings, not words"),
            tr("Both texts are sent to the embeddings model. A score close to 1 means the model sees them as very "
               "similar in meaning; around 0 means unrelated."))
        embed_layout.addWidget(self.embed_empty)
        embed_layout.addStretch(1)
        self.embed_page.setWidget(embed_content)
        ws_layout.addWidget(self.embed_page, 1)
        self.embed_page.hide()

        # --- speed test page -------------------------------------------------
        self.speed_page = QScrollArea()
        self.speed_page.setWidgetResizable(True)
        self.speed_page.setFrameShape(QFrame.Shape.NoFrame)
        self.speed_page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.speed_page.setStyleSheet("QScrollArea { background: transparent; }")
        speed_content = QWidget()
        speed_content.setObjectName("transparent")
        speed_layout = QVBoxLayout(speed_content)
        speed_layout.setContentsMargins(0, 0, 6, 0)
        speed_layout.setSpacing(12)

        speed_form = QFrame()
        speed_form.setProperty("card", True)
        sf_layout = QVBoxLayout(speed_form)
        sf_layout.setContentsMargins(16, 14, 16, 14)
        sf_layout.setSpacing(10)
        sf_layout.addWidget(make_label(tr("SPEED TEST PROMPT"), "kpiLabel"))
        self.speed_prompt = QPlainTextEdit(tr("Write a short paragraph about running AI locally with OpenVINO."))
        self.speed_prompt.setPlaceholderText(tr("Write a prompt to measure generation speed…"))
        self.speed_prompt.setMinimumHeight(88)
        self.speed_prompt.setMaximumHeight(150)
        sf_layout.addWidget(self.speed_prompt)
        speed_opts = QHBoxLayout()
        speed_opts.setSpacing(8)
        speed_opts.addWidget(make_label(tr("Runs"), "fieldLabel"))
        self.speed_runs = QSpinBox()
        self.speed_runs.setRange(1, 10)
        self.speed_runs.setValue(3)
        self.speed_runs.setFixedWidth(70)
        self.speed_runs.setToolTip(tr("How many times to run the same prompt; results are averaged."))
        speed_opts.addWidget(self.speed_runs)
        speed_opts.addWidget(make_label(tr("Max tokens"), "fieldLabel"))
        self.speed_tokens = QSpinBox()
        self.speed_tokens.setRange(16, 4096)
        self.speed_tokens.setSingleStep(16)
        self.speed_tokens.setValue(128)
        self.speed_tokens.setFixedWidth(92)
        self.speed_tokens.setToolTip(tr("Generation limit for each run; keep it modest so the test is quick."))
        speed_opts.addWidget(self.speed_tokens)
        speed_opts.addStretch(1)
        self.btn_speed = AppButton(tr("Run speed test"), "primary", "play", slot=self.run_speed_test,
                                   icon_size=14)
        speed_opts.addWidget(self.btn_speed)
        self.btn_speed_stop = AppButton(tr("Stop"), "stop", "stop", slot=self.stop_speed_test, icon_size=12)
        self.btn_speed_stop.hide()
        speed_opts.addWidget(self.btn_speed_stop)
        sf_layout.addLayout(speed_opts)
        self.speed_hint = make_label("", "faint")
        self.speed_hint.setStyleSheet("font-size: 11px;")
        sf_layout.addWidget(self.speed_hint)
        speed_layout.addWidget(speed_form)

        self.speed_result_card = QFrame()
        self.speed_result_card.setProperty("card", True)
        sr_layout = QVBoxLayout(self.speed_result_card)
        sr_layout.setContentsMargins(20, 18, 20, 18)
        sr_layout.setSpacing(12)
        sr_layout.addWidget(make_label(tr("GENERATION SPEED"), "kpiLabel"))
        speed_metric_row = QHBoxLayout()
        speed_metric_row.setSpacing(10)
        self.speed_value = make_label("0.0", "bigMetric")
        self.speed_value.setStyleSheet("font-size: 34px; font-weight: 700;")
        speed_metric_row.addWidget(self.speed_value)
        speed_metric_col = QVBoxLayout()
        speed_metric_col.setSpacing(2)
        speed_metric_col.addWidget(make_label("tok/s", "muted"))
        speed_metric_col.addWidget(make_label(tr("tokens per second (end to end)"), "faint"))
        speed_metric_row.addLayout(speed_metric_col, 1)
        sr_layout.addLayout(speed_metric_row)
        speed_grid = QGridLayout()
        speed_grid.setHorizontalSpacing(16)
        speed_grid.setVerticalSpacing(10)
        self.speed_stat_values: dict[str, QLabel] = {}
        speed_stats = (
            ("decoding", tr("After first token")),
            ("ttft", tr("Avg time to first token")),
            ("tokens", tr("Completion tokens")),
            ("prompt", tr("Prompt tokens")),
            ("total", tr("Total time")),
            ("runs", tr("Runs")),
        )
        for idx, (key, caption) in enumerate(speed_stats):
            cell = QVBoxLayout()
            cell.setSpacing(1)
            cell.addWidget(make_label(caption.upper(), "kpiLabel"))
            val = make_label("—")
            val.setStyleSheet("font-weight: 600;")
            cell.addWidget(val)
            self.speed_stat_values[key] = val
            speed_grid.addLayout(cell, idx // 3, idx % 3)
        sr_layout.addLayout(speed_grid)
        self.speed_samples_label = make_label("", "mono", wrap=True, selectable=True)
        self.speed_samples_label.setStyleSheet("font-size: 11px;")
        sr_layout.addWidget(self.speed_samples_label)
        self.speed_result_card.hide()
        speed_layout.addWidget(self.speed_result_card)

        self.speed_empty = EmptyState(
            "clock", tr("Measure tokens per second"),
            tr("Runs your prompt several times against the selected model and reports tokens per second, time to "
               "first token and token counts. Generation is streamed with temperature 0 for repeatable results."))
        speed_layout.addWidget(self.speed_empty)
        speed_layout.addStretch(1)
        self.speed_page.setWidget(speed_content)
        ws_layout.addWidget(self.speed_page, 1)
        self.speed_page.hide()

        # --- image generation page -------------------------------------------
        self.image_page = QScrollArea()
        self.image_page.setWidgetResizable(True)
        self.image_page.setFrameShape(QFrame.Shape.NoFrame)
        self.image_page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.image_page.setStyleSheet("QScrollArea { background: transparent; }")
        image_content = QWidget()
        image_content.setObjectName("transparent")
        image_layout = QVBoxLayout(image_content)
        image_layout.setContentsMargins(0, 0, 6, 0)
        image_layout.setSpacing(12)

        image_form = QFrame()
        image_form.setProperty("card", True)
        imf_layout = QVBoxLayout(image_form)
        imf_layout.setContentsMargins(16, 14, 16, 14)
        imf_layout.setSpacing(8)
        imf_layout.addWidget(make_label(tr("PROMPT"), "kpiLabel"))
        self.image_prompt = QPlainTextEdit()
        self.image_prompt.setPlaceholderText(tr("Describe the image you want to generate…"))
        self.image_prompt.setMinimumHeight(88)
        self.image_prompt.setMaximumHeight(150)
        imf_layout.addWidget(self.image_prompt)
        self.image_negative = QLineEdit()
        self.image_negative.setPlaceholderText(tr("Negative prompt (optional): what to avoid"))
        imf_layout.addWidget(self.image_negative)
        image_opts = QHBoxLayout()
        image_opts.setSpacing(8)
        image_opts.addWidget(make_label(tr("Size"), "fieldLabel"))
        self.image_size_combo = QComboBox()
        self.image_size_combo.setEditable(True)
        self.image_size_combo.addItems(list(IMAGE_SIZES))
        self.image_size_combo.setCurrentText("auto")
        self.image_size_combo.setMinimumWidth(110)
        self.image_size_combo.setToolTip(tr("Image size as WIDTHxHEIGHT, or auto for the model's default size."))
        image_opts.addWidget(self.image_size_combo)
        image_opts.addWidget(make_label(tr("Steps"), "fieldLabel"))
        self.image_steps_spin = QSpinBox()
        self.image_steps_spin.setRange(0, 150)
        self.image_steps_spin.setSpecialValueText(tr("Model default"))
        self.image_steps_spin.setValue(0)
        self.image_steps_spin.setFixedWidth(132)
        self.image_steps_spin.setToolTip(tr("num_inference_steps: more steps improve detail but take longer."))
        image_opts.addWidget(self.image_steps_spin)
        image_opts.addWidget(make_label(tr("Guidance"), "fieldLabel"))
        self.image_guidance_spin = QDoubleSpinBox()
        self.image_guidance_spin.setRange(0.0, 20.0)
        self.image_guidance_spin.setSingleStep(0.5)
        self.image_guidance_spin.setDecimals(1)
        self.image_guidance_spin.setSpecialValueText(tr("Model default"))
        self.image_guidance_spin.setValue(0.0)
        self.image_guidance_spin.setFixedWidth(132)
        self.image_guidance_spin.setToolTip(tr("guidance_scale: how strongly the image follows the prompt."))
        image_opts.addWidget(self.image_guidance_spin)
        image_opts.addWidget(make_label(tr("Seed"), "fieldLabel"))
        self.image_seed_spin = QSpinBox()
        self.image_seed_spin.setRange(0, 2147483647)
        self.image_seed_spin.setSpecialValueText(tr("Random"))
        self.image_seed_spin.setValue(0)
        self.image_seed_spin.setFixedWidth(104)
        self.image_seed_spin.setToolTip(tr("rng_seed: repeat the same seed to reproduce an image."))
        image_opts.addWidget(self.image_seed_spin)
        image_opts.addStretch(1)
        imf_layout.addLayout(image_opts)
        image_actions = QHBoxLayout()
        image_actions.setSpacing(10)
        self.btn_generate = AppButton(tr("Generate image"), "primary", "image", slot=self.run_image_generation,
                                      icon_size=15)
        image_actions.addWidget(self.btn_generate)
        self.btn_image_stop = AppButton(tr("Stop"), "stop", "stop", slot=self.stop_image_generation, icon_size=12)
        self.btn_image_stop.hide()
        image_actions.addWidget(self.btn_image_stop)
        self.image_hint = make_label("", "faint")
        self.image_hint.setStyleSheet("font-size: 11px;")
        image_actions.addWidget(self.image_hint, 1)
        imf_layout.addLayout(image_actions)
        image_layout.addWidget(image_form)

        self.image_result_card = QFrame()
        self.image_result_card.setProperty("card", True)
        ir_layout = QVBoxLayout(self.image_result_card)
        ir_layout.setContentsMargins(18, 18, 18, 16)
        ir_layout.setSpacing(10)
        self.image_preview = QLabel("")
        self.image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_preview.setMinimumHeight(240)
        self.image_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.image_preview.setStyleSheet("background: transparent; border: none;")
        ir_layout.addWidget(self.image_preview)
        image_bottom = QHBoxLayout()
        image_bottom.setSpacing(10)
        self.image_meta = make_label("", "faint")
        self.image_meta.setStyleSheet("font-size: 11px;")
        image_bottom.addWidget(self.image_meta, 1)
        self.btn_save_image = AppButton(tr("Save image…"), "secondary", "download", slot=self.save_image_dialog,
                                        icon_size=14)
        image_bottom.addWidget(self.btn_save_image)
        ir_layout.addLayout(image_bottom)
        self.image_result_card.hide()
        image_layout.addWidget(self.image_result_card)

        self.image_empty = EmptyState(
            "image", tr("Generate images locally"),
            tr("Add an image generation model (for example FLUX or Stable Diffusion) to the deployment, then "
               "describe the picture you want. Images are rendered by your local OVMS server."))
        image_layout.addWidget(self.image_empty)
        image_layout.addStretch(1)
        self.image_page.setWidget(image_content)
        ws_layout.addWidget(self.image_page, 1)
        self.image_page.hide()

        self.stack.addWidget(workspace)
        self._update_welcome()
        self._on_mode_changed(self.mode)

    # --------------------------------------------------------------- status/model
    def _apply_status(self, status: ServerStatus) -> None:
        self._status = status
        self._online = status.active
        self.server_badge.set(status.label, status.tone)
        self.endpoint_label.setText(f"127.0.0.1:{status.port}{config.API_PREFIX}" if self._online else "")
        self.stack.setCurrentIndex(1 if self._online else 0)
        if not self._online:
            if self.chat_task and self.chat_task.isRunning():
                self.stop_generation()
            if self.speed_task and self.speed_task.isRunning():
                self.stop_speed_test()
            if self.image_task and self.image_task.isRunning():
                self.stop_image_generation()
        self._refresh_models()
        self._update_send_enabled()
        self._update_image_controls()
        self._update_speed_controls()

    def _model_entries(self):
        status = self._status
        return classify_models(status.deployment, status.served_models, status.state)

    def _refresh_models(self) -> None:
        chat, emb, img = self._model_entries()
        self.chat_models, self.embed_models, self.image_models = chat, emb, img
        for combo, entries, empty_text in (
            (self.chat_model_combo, chat, tr("No chat model in the deployment")),
            (self.embed_model_combo, emb, tr("No embeddings model in the deployment")),
            (self.image_model_combo, img, tr("No image model in the deployment")),
        ):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if not entries:
                combo.addItem(empty_text, None)
            for name, label in entries:
                combo.addItem(label, name)
            idx = combo.findData(current) if current else -1
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)
        self._update_welcome()
        self._update_embed_controls()
        self._update_image_controls()
        self._update_speed_controls()
        self._update_spec_label()

    def _update_welcome(self) -> None:
        model = self.chat_model_combo.currentData()
        if model:
            self.welcome_text.setText(tr("You are talking to “{model}” on your local OVMS server. Try one of these "
                                         "prompts or write your own.").format(model=model))
        else:
            self.welcome_text.setText(tr("No chat model is available yet. Add a text generation model on the Server "
                                         "page and start the server."))
        for btn in self.suggestion_buttons:
            btn.setEnabled(bool(model) and self._online)

    def _on_chat_model_changed(self) -> None:
        self._update_welcome()
        self._update_spec_label()

    def _update_spec_label(self) -> None:
        model = self.chat_model_combo.currentData()
        entry = None
        if model and self._status and self._status.deployment:
            entry = self._status.deployment.entry_for(model)
        text = ""
        if entry is not None:
            options = normalize_model_options(entry.options)
            if options["spec_mode"] == "mtp":
                text = tr("Deployed with MTP")
            elif options["spec_mode"] == "draft":
                name = options["draft_path"].rsplit("/", 1)[-1] or "draft"
                text = tr("Deployed with draft: {name}").format(name=name)
        self.model_spec_label.setText(text)
        self.model_spec_label.setVisible(bool(text))

    def _update_tree_controls(self) -> None:
        active = bool(self.btn_tree.isChecked())
        self.btn_tree._refresh_icon()
        self.tree_box.setVisible(active)
        streaming = bool(self.chat_task and self.chat_task.isRunning())
        self.branch_spin.setEnabled(active and not streaming)
        self.depth_spin.setEnabled(active and not streaming)

    def _build_extra_body(self) -> dict:
        """OpenVINO GenAI speculative decoding parameters for the chat request."""
        body: dict = {}
        tokens = int(self.assist_spin.value())
        if tokens > 0:
            body["num_assistant_tokens"] = tokens
        if self.btn_tree.isChecked():
            body.setdefault("num_assistant_tokens", 5)
            body["branching_factor"] = int(self.branch_spin.value())
            body["tree_depth"] = int(self.depth_spin.value())
        return body

    def _update_send_enabled(self) -> None:
        streaming = bool(self.chat_task and self.chat_task.isRunning())
        speed_busy = bool(self.speed_task and self.speed_task.isRunning())
        model = self.chat_model_combo.currentData()
        self.btn_send.setVisible(not streaming)
        self.btn_stop.setVisible(streaming)
        self.btn_send.setEnabled(bool(model) and self._online and not streaming)
        self.chat_input.setEnabled(bool(model) and self._online)
        self.temp_spin.setEnabled(not streaming)
        self.tokens_spin.setEnabled(not streaming)
        self.chat_model_combo.setEnabled(not streaming and not speed_busy)
        self.assist_spin.setEnabled(not streaming)
        self.btn_tree.setEnabled(not streaming)
        self._update_tree_controls()

    def _update_embed_controls(self) -> None:
        busy = bool(self.embed_task and self.embed_task.isRunning())
        has_model = bool(self.embed_model_combo.currentData())
        self.btn_embed.setEnabled(has_model and self._online and not busy)
        self.embed_model_combo.setEnabled(not busy)
        if not has_model:
            self.embed_hint.setText(tr("Add an embeddings model (for example Qwen3-Embedding or bge-m3) to the "
                                       "deployment to use this tab."))
        elif busy:
            self.embed_hint.setText(tr("Embedding texts…"))
        else:
            self.embed_hint.setText("")

    def _update_speed_controls(self) -> None:
        busy = bool(self.speed_task and self.speed_task.isRunning())
        chat_busy = bool(self.chat_task and self.chat_task.isRunning())
        has_model = bool(self.chat_model_combo.currentData())
        self.btn_speed.setVisible(not busy)
        self.btn_speed_stop.setVisible(busy)
        self.btn_speed.setEnabled(has_model and self._online and not busy and not chat_busy)
        self.chat_model_combo.setEnabled(not busy and not chat_busy)
        for widget in (self.speed_prompt, self.speed_runs, self.speed_tokens):
            widget.setEnabled(not busy and self._online)
        if not self._online:
            hint = ""
        elif not has_model:
            hint = tr("Add a text generation model to the deployment to measure its speed.")
        elif busy:
            if self._speed_run_total:
                hint = tr("Run {index} of {total}…").format(index=self._speed_run_index or 1,
                                                            total=self._speed_run_total)
            else:
                hint = tr("Warming up…")
        else:
            hint = ""
        self.speed_hint.setText(hint)

    def _update_image_controls(self) -> None:
        busy = bool(self.image_task and self.image_task.isRunning())
        has_model = bool(self.image_model_combo.currentData())
        self.btn_generate.setVisible(not busy)
        self.btn_image_stop.setVisible(busy)
        self.btn_generate.setEnabled(has_model and self._online and not busy)
        self.image_model_combo.setEnabled(not busy)
        for widget in (self.image_prompt, self.image_negative, self.image_size_combo, self.image_steps_spin,
                       self.image_guidance_spin, self.image_seed_spin):
            widget.setEnabled(not busy and self._online)
        if not self._online:
            hint = ""
        elif not has_model:
            hint = tr("Add an image generation model (for example FLUX or Stable Diffusion) to the deployment to "
                      "use this tab.")
        elif busy:
            hint = tr("Generating image…")
        else:
            hint = ""
        self.image_hint.setText(hint)

    def _on_mode_changed(self, mode: str) -> None:
        self.mode = mode
        self.chat_page.setVisible(mode == "chat")
        self.embed_page.setVisible(mode == "embed")
        self.speed_page.setVisible(mode == "speed")
        self.image_page.setVisible(mode == "image")
        self.chat_params.setVisible(mode == "chat")
        self.spec_row.setVisible(mode == "chat")
        self.chat_model_combo.setVisible(mode in ("chat", "speed"))
        self.embed_model_combo.setVisible(mode == "embed")
        self.image_model_combo.setVisible(mode == "image")
        self.btn_clear.setVisible(mode == "chat")
        if mode == "embed":
            self._update_embed_controls()
        elif mode == "speed":
            self._update_speed_controls()
        elif mode == "image":
            self._update_image_controls()
        else:
            self._update_send_enabled()

    # --------------------------------------------------------------------- chat
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.chat_input and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    return False
                self.send_message()
                return True
        return super().eventFilter(obj, event)

    def use_suggestion(self, text: str) -> None:
        self.chat_input.setPlainText(tr(text))
        self.send_message()

    def send_message(self) -> None:
        if self.chat_task and self.chat_task.isRunning():
            return
        text = self.chat_input.toPlainText().strip()
        if not text or not self._online:
            return
        model = self.chat_model_combo.currentData()
        if not model:
            self.window.toast(tr("No chat model is available"))
            return
        self.chat_input.clear()
        self.welcome.hide()
        self.history.append({"role": "user", "content": text})
        self._add_user_bubble(text)
        bubble = AssistantMessage()
        bubble.set_model(model)
        bubble.set_waiting(tr("Thinking…"))
        bubble.apply_theme(self.window.palette_obj)
        row = QWidget()
        row.setObjectName("transparent")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(bubble, 0)
        row_layout.addStretch(1)
        self.messages_layout.insertWidget(self.messages_layout.count() - 1, row)
        bubble._row = row  # type: ignore[attr-defined]
        self._active_bubble = bubble
        self._stopping = False
        self._scroll_to_bottom()

        history = [dict(m) for m in self.history[-12:]]
        base = self._status.base_url
        temperature = float(self.temp_spin.value())
        max_tokens = int(self.tokens_spin.value())
        extra_body = self._build_extra_body()

        def job(t: Task):
            def on_response(response):
                self._active_response = response

            result = chat_completion(
                base, model, history, max_tokens=max_tokens, temperature=temperature, stream=True,
                on_delta=lambda d: self.chat_delta.emit(d),
                on_reasoning=lambda r: self.chat_reasoning.emit(r),
                on_response=on_response, cancel_event=t.cancel_event, extra_body=extra_body,
            )
            return result

        task = Task("chat", job)
        self.chat_task = task
        task.succeeded.connect(self._on_chat_succeeded)
        task.failed.connect(self._on_chat_failed)
        self.window.run_task(task)
        self._update_send_enabled()

    def _add_user_bubble(self, text: str) -> None:
        row = QWidget()
        row.setObjectName("transparent")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        label = QLabel(text)
        label.setObjectName("chatUser")
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setMaximumWidth(640)
        label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        layout.addWidget(label, 0)
        self.messages_layout.insertWidget(self.messages_layout.count() - 1, row)
        self._scroll_to_bottom()

    def _on_delta(self, text: str) -> None:
        bubble = self._active_bubble
        if bubble is None:
            return
        if not bubble.raw_text:
            bubble.content_label.setStyleSheet("")  # restore padding/border from the global stylesheet
            bubble.collapse_reasoning()
        bubble.append_text(text)
        self._scroll_to_bottom()

    def _on_reasoning(self, text: str) -> None:
        bubble = self._active_bubble
        if bubble is None:
            return
        bubble.append_reasoning(text)
        self._scroll_to_bottom()

    def _on_chat_succeeded(self, result: ChatResult) -> None:
        bubble = self._active_bubble
        self._active_response = None
        self.chat_task = None
        self._stopping = False  # reset; the cancelled-without-text branch returns early below
        if bubble is None:
            self._update_send_enabled()
            return
        if result.cancelled:
            if bubble.raw_text:
                self.history.append({"role": "assistant", "content": bubble.raw_text})
                bubble.finish(tr("Stopped · {seconds} s").format(seconds=f"{result.elapsed:.1f}"))
            else:
                bubble.set_waiting(tr("Stopped before the model answered."))
                bubble.finish(tr("Stopped"))
                self.history.pop()
        else:
            text = result.text.strip() or result.reasoning.strip()
            if not result.text.strip():
                bubble.set_waiting(result.reasoning.strip() or tr("The model returned an empty reply."))
                if result.reasoning.strip():
                    bubble.raw_text = result.reasoning.strip()
                    bubble.btn_copy.show()
                bubble.finish(tr("No final answer (reasoning only)"))
                self.history.append({"role": "assistant", "content": text})
            else:
                self.history.append({"role": "assistant", "content": result.text})
                bubble.collapse_reasoning()
                tokens = result.effective_completion_tokens
                estimated = result.tokens_estimated
                speed = (tokens / result.elapsed) if (tokens and result.elapsed > 0) else 0.0
                parts = []
                if tokens:
                    if estimated:
                        parts.append(tr("≈{tokens} tokens").format(tokens=human_count(tokens)))
                    else:
                        parts.append(tr("{tokens} tokens").format(tokens=human_count(tokens)))
                parts.append(tr("{seconds} s").format(seconds=f"{result.elapsed:.1f}"))
                if speed:
                    parts.append(tr("{speed} tok/s").format(speed=f"{speed:.1f}"))
                if result.finish_reason and result.finish_reason not in ("stop", "eos"):
                    parts.append(tr("finish: {reason}").format(reason=result.finish_reason))
                bubble.finish("  ·  ".join(parts))
        self._active_bubble = None
        self._update_send_enabled()
        self._scroll_to_bottom()

    def _on_chat_failed(self, error: str) -> None:
        bubble = self._active_bubble
        self._active_response = None
        cancelled = self._stopping or error == tr("Cancelled")
        self._stopping = False
        self.chat_task = None
        if cancelled and bubble is not None and bubble.raw_text:
            self.history.append({"role": "assistant", "content": bubble.raw_text})
            bubble.finish(tr("Stopped"))
        elif cancelled:
            self._remove_bubble(bubble)
            self.history.pop()  # the user message did not get an answer
            self._add_error_bubble(tr("Generation stopped."))
        else:
            self._remove_bubble(bubble)
            self.history.pop()
            self._add_error_bubble(tr("Request failed: {error}").format(error=error))
        self._active_bubble = None
        self._update_send_enabled()
        self._scroll_to_bottom()

    def _remove_bubble(self, bubble: AssistantMessage | None) -> None:
        if bubble is None:
            return
        row = getattr(bubble, "_row", None)
        if row is not None:
            self.messages_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()

    def _add_error_bubble(self, text: str) -> None:
        row = QWidget()
        row.setObjectName("transparent")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(text)
        label.setObjectName("chatError")
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setMaximumWidth(720)
        layout.addWidget(label, 0)
        layout.addStretch(1)
        self.messages_layout.insertWidget(self.messages_layout.count() - 1, row)

    def stop_generation(self) -> None:
        task = self.chat_task
        if task is not None and task.isRunning():
            self._stopping = True
            task.cancel()
            response = self._active_response
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            if self._active_bubble is not None:
                self._active_bubble.meta_label.setText(tr("Stopping…"))

    def clear_conversation(self) -> None:
        if self.chat_task and self.chat_task.isRunning():
            self.stop_generation()
        self.history.clear()
        # Remove every widget except the welcome placeholder and the trailing stretch.
        for idx in range(self.messages_layout.count() - 1, -1, -1):
            item = self.messages_layout.itemAt(idx)
            widget = item.widget() if item is not None else None
            if widget is not None and widget is not self.welcome:
                self.messages_layout.takeAt(idx)
                widget.setParent(None)
                widget.deleteLater()
        self.welcome.show()
        self._active_bubble = None
        self._update_welcome()

    def _scroll_to_bottom(self) -> None:
        if self._chat_scroll_pending:
            return
        self._chat_scroll_pending = True

        def do_scroll() -> None:
            self._chat_scroll_pending = False
            bar = self.chat_scroll.verticalScrollBar()
            bar.setValue(bar.maximum())

        QTimer.singleShot(0, do_scroll)

    # --------------------------------------------------------------- embeddings
    def run_embeddings(self) -> None:
        if self.embed_task and self.embed_task.isRunning():
            return
        model = self.embed_model_combo.currentData()
        text_a = self.text_a.toPlainText().strip()
        text_b = self.text_b.toPlainText().strip()
        if not model:
            return
        if not text_a or not text_b:
            self.window.toast(tr("Enter text in both fields"))
            return
        base = self._status.base_url
        self.embed_empty.hide()
        self.embed_result_card.hide()
        self.embed_hint.setText(tr("Embedding texts…"))

        def job(t: Task):
            result = embed(base, model, [text_a, text_b])
            return text_a, text_b, result

        task = Task("embed", job)
        self.embed_task = task
        task.succeeded.connect(self._on_embed_succeeded)
        task.failed.connect(self._on_embed_failed)
        self.window.run_task(task)
        self._update_embed_controls()

    def _on_embed_succeeded(self, payload) -> None:
        text_a, text_b, result = payload
        self.embed_task = None
        vectors = result.vectors
        if len(vectors) < 2:
            self._on_embed_failed(tr("OVMS returned fewer vectors than inputs."))
            return
        score = cosine_similarity(vectors[0], vectors[1])
        self.sim_value.setText(f"{score:.3f}")
        if score >= 0.8:
            tone, text = "green", tr("Very similar meaning")
        elif score >= 0.55:
            tone, text = "teal", tr("Related topics")
        elif score >= 0.3:
            tone, text = "amber", tr("Loosely related")
        else:
            tone, text = "muted", tr("Different meaning")
        self.sim_badge.set(text, tone)
        self.sim_explain.setText(
            tr("Cosine similarity between the two {dim}-dimensional vectors. Values near 1 mean the texts point in "
               "the same semantic direction.").format(dim=len(vectors[0])))
        self.embed_vectors_label.setText(
            tr("Text A  {vec}\nText B  {vec2}").format(vec=vector_preview(vectors[0]), vec2=vector_preview(vectors[1])))
        self.embed_result_card.show()
        self._update_embed_controls()
        self.window.log(tr("Embeddings computed with {model}: similarity {score:.3f} ({dim} dims)").format(
            model=self.embed_model_combo.currentData(), score=score, dim=len(vectors[0])), "ok")

    def _on_embed_failed(self, error: str) -> None:
        self.embed_task = None
        self._update_embed_controls()
        self.embed_empty.set_text(tr("Embedding request failed"), error)
        self.embed_empty.show()
        self.window.log(tr("Embedding request failed: {error}").format(error=error), "err")

    # ---------------------------------------------------------------- speed test
    def _on_speed_progress(self, index: int, total: int) -> None:
        self._speed_run_index = index
        self._speed_run_total = total
        if self.speed_task and self.speed_task.isRunning():
            self.speed_hint.setText(tr("Run {index} of {total}…").format(index=index, total=total))

    def run_speed_test(self) -> None:
        if self.speed_task and self.speed_task.isRunning():
            return
        if not self._online:
            return
        model = self.chat_model_combo.currentData()
        prompt = self.speed_prompt.toPlainText().strip()
        if not model:
            self.window.toast(tr("No chat model is available"))
            return
        if not prompt:
            self.window.toast(tr("Enter a prompt for the speed test"))
            return
        runs = int(self.speed_runs.value())
        max_tokens = int(self.speed_tokens.value())
        base = self._status.base_url
        self.speed_result_card.hide()
        self.speed_empty.hide()
        self._speed_run_index = 0
        self._speed_run_total = runs
        self.speed_hint.setText(tr("Warming up…"))

        def job(t: Task):
            samples: list[SpeedSample] = []

            def on_response(response):
                self._active_speed_response = response

            for idx in range(runs):
                if t.cancelled():
                    break
                self.speed_progress.emit(idx + 1, runs)
                result = chat_completion(
                    base, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens,
                    temperature=0.0, stream=True, on_response=on_response, cancel_event=t.cancel_event,
                    include_usage=True,
                )
                if result.cancelled:
                    break
                samples.append(SpeedSample.from_chat_result(result))
            return samples

        task = Task("speed", job)
        self.speed_task = task
        task.succeeded.connect(self._on_speed_succeeded)
        task.failed.connect(self._on_speed_failed)
        self.window.run_task(task)
        self._update_speed_controls()

    def _on_speed_succeeded(self, samples: list[SpeedSample]) -> None:
        self.speed_task = None
        self._active_speed_response = None
        self._speed_run_index = 0
        self._speed_run_total = 0
        self._update_speed_controls()
        if not samples:
            self._on_speed_failed(tr("The speed test returned no runs."))
            return
        report = SpeedReport(list(samples))
        self.speed_value.setText(f"{report.tokens_per_second:.1f}")
        self.speed_stat_values["decoding"].setText(
            tr("{speed} tok/s").format(speed=f"{report.decoding_tokens_per_second:.1f}"))
        self.speed_stat_values["ttft"].setText(tr("{seconds} s").format(seconds=f"{report.avg_ttft:.2f}"))
        prefix = "≈" if report.any_estimated else ""
        self.speed_stat_values["tokens"].setText(prefix + human_count(report.total_tokens))
        self.speed_stat_values["prompt"].setText(
            (prefix + human_count(report.prompt_tokens)) if report.prompt_tokens else "—")
        self.speed_stat_values["total"].setText(tr("{seconds} s").format(seconds=f"{report.total_elapsed:.1f}"))
        self.speed_stat_values["runs"].setText(str(len(report.samples)))
        lines = []
        for idx, sample in enumerate(report.samples, 1):
            mark = "≈" if sample.estimated else ""
            lines.append(tr("Run {index}: {tokens} tok · {seconds} s · {speed} tok/s · TTFT {ttft} s").format(
                index=idx, tokens=mark + human_count(sample.completion_tokens), seconds=f"{sample.elapsed:.2f}",
                speed=f"{sample.tokens_per_second:.1f}", ttft=f"{sample.ttft:.2f}"))
        self.speed_samples_label.setText("\n".join(lines))
        self.speed_result_card.show()
        self.speed_empty.hide()
        model = self.chat_model_combo.currentData()
        self.window.log(tr("Speed test with {model}: {speed} tok/s end to end, {decoding} tok/s after first token, "
                           "TTFT {ttft} s ({runs} runs)").format(
            model=model, speed=f"{report.tokens_per_second:.1f}",
            decoding=f"{report.decoding_tokens_per_second:.1f}", ttft=f"{report.avg_ttft:.2f}",
            runs=len(report.samples)), "ok")

    def _on_speed_failed(self, error: str) -> None:
        cancelled = error == tr("Cancelled")
        self.speed_task = None
        self._active_speed_response = None
        self._speed_run_index = 0
        self._speed_run_total = 0
        self._update_speed_controls()
        if cancelled:
            self.speed_hint.setText(tr("Stopped"))
            if not self.speed_result_card.isVisible():
                self.speed_empty.set_text(tr("Speed test stopped"), tr("Start a new run when you are ready."))
                self.speed_empty.show()
            self.window.log(tr("Speed test cancelled"), "warn")
        else:
            self.speed_empty.set_text(tr("Speed test failed"), error)
            self.speed_empty.show()
            self.speed_result_card.hide()
            self.window.log(tr("Speed test failed: {error}").format(error=error), "err")

    def stop_speed_test(self) -> None:
        task = self.speed_task
        if task is not None and task.isRunning():
            task.cancel()
            response = self._active_speed_response
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            self.speed_hint.setText(tr("Stopping…"))

    # ---------------------------------------------------------- image generation
    def _image_params(self):
        size = self.image_size_combo.currentText().strip().lower() or "auto"
        if size != "auto" and not re.fullmatch(r"\d{2,5}x\d{2,5}", size):
            self.window.toast(tr("Size must be WIDTHxHEIGHT, for example 512x512, or auto"))
            return None
        steps = int(self.image_steps_spin.value())
        guidance = float(self.image_guidance_spin.value())
        seed = int(self.image_seed_spin.value())
        return (size, self.image_negative.text().strip(), steps or None,
                guidance if guidance > 0 else None, seed or None)

    def run_image_generation(self) -> None:
        if self.image_task and self.image_task.isRunning():
            return
        if not self._online:
            return
        model = self.image_model_combo.currentData()
        prompt = self.image_prompt.toPlainText().strip()
        if not model:
            self.window.toast(tr("No image generation model is available"))
            return
        if not prompt:
            self.window.toast(tr("Describe the image you want to generate"))
            return
        params = self._image_params()
        if params is None:
            return
        size, negative, steps, guidance, seed = params
        base = self._status.base_url
        self._last_image_model = model
        self.image_result_card.hide()
        self.image_empty.hide()
        self.image_hint.setText(tr("Generating image…"))

        def job(t: Task):
            def on_response(response):
                self._active_image_response = response

            return generate_image(
                base, model, prompt, size=size, negative_prompt=negative, num_inference_steps=steps,
                guidance_scale=guidance, seed=seed, on_response=on_response, cancel_event=t.cancel_event,
            )

        task = Task("image", job)
        self.image_task = task
        task.succeeded.connect(self._on_image_succeeded)
        task.failed.connect(self._on_image_failed)
        self.window.run_task(task)
        self._update_image_controls()

    def _on_image_succeeded(self, result: ImageResult) -> None:
        self.image_task = None
        self._active_image_response = None
        self._update_image_controls()
        if not result.images:
            self._on_image_failed(tr("OVMS returned no images."))
            return
        data = result.images[0]
        pixmap = QPixmap()
        if not pixmap.loadFromData(data):
            self._on_image_failed(tr("Could not decode the generated image."))
            return
        self._last_image_bytes = data
        self._last_image_pixmap = pixmap
        max_width = 560
        shown = pixmap
        if pixmap.width() > max_width:
            shown = pixmap.scaledToWidth(max_width, Qt.TransformationMode.SmoothTransformation)
        self.image_preview.setPixmap(shown)
        self.image_meta.setText(tr("{model} · {width}×{height} px · {seconds} s").format(
            model=self._last_image_model or "—", width=pixmap.width(), height=pixmap.height(),
            seconds=f"{result.elapsed:.1f}"))
        self.image_result_card.show()
        self.image_empty.hide()
        self.window.log(tr("Image generated with {model} in {seconds} s ({width}×{height} px)").format(
            model=self._last_image_model or "—", seconds=f"{result.elapsed:.1f}",
            width=pixmap.width(), height=pixmap.height()), "ok")

    def _on_image_failed(self, error: str) -> None:
        cancelled = error == tr("Cancelled")
        self.image_task = None
        self._active_image_response = None
        self._update_image_controls()
        if cancelled:
            self.image_hint.setText(tr("Stopped"))
            if not self.image_result_card.isVisible():
                self.image_empty.set_text(tr("Image generation stopped"),
                                          tr("Describe the image and try again when you are ready."))
                self.image_empty.show()
            self.window.log(tr("Image generation cancelled"), "warn")
        else:
            self.image_empty.set_text(tr("Image generation failed"), error)
            self.image_empty.show()
            self.image_result_card.hide()
            self.window.log(tr("Image generation failed: {error}").format(error=error), "err")

    def stop_image_generation(self) -> None:
        task = self.image_task
        if task is not None and task.isRunning():
            task.cancel()
            response = self._active_image_response
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            self.image_hint.setText(tr("Stopping…"))

    def save_image_dialog(self) -> None:
        if not self._last_image_bytes:
            return
        default = str(Path.home() / "vinodeck-image.png")
        path, _filter = QFileDialog.getSaveFileName(self, tr("Save image"), default, tr("PNG image (*.png)"))
        if path:
            self.save_image_to(path)

    def save_image_to(self, path: str) -> bool:
        if not self._last_image_bytes:
            return False
        try:
            Path(path).write_bytes(self._last_image_bytes)
        except OSError as exc:
            self.window.toast(tr("Could not save the image: {error}").format(error=exc))
            return False
        self.window.toast(tr("Image saved to {path}").format(path=path))
        self.window.log(tr("Image saved: {path}").format(path=path), "ok")
        return True

    # -------------------------------------------------------------------- hooks
    def on_show(self) -> None:
        self._apply_status(self.window.server_status)

    def on_status_changed(self, status: ServerStatus) -> None:
        self._apply_status(status)

    def on_task_finished(self, task: Task, ok: bool) -> None:
        if task.title == "chat":
            if self.chat_task is task:
                self.chat_task = None
                self._active_response = None
                self._update_send_enabled()
        elif task.title == "embed":
            if self.embed_task is task:
                self.embed_task = None
                self._update_embed_controls()
        elif task.title == "speed":
            if self.speed_task is task:
                self.speed_task = None
                self._active_speed_response = None
                self._speed_run_index = 0
                self._speed_run_total = 0
                self._update_speed_controls()
        elif task.title == "image":
            if self.image_task is task:
                self.image_task = None
                self._active_image_response = None
                self._update_image_controls()

    def shutdown(self) -> None:
        if self.chat_task and self.chat_task.isRunning():
            self.stop_generation()
        if self.embed_task and self.embed_task.isRunning():
            self.embed_task.cancel()
        if self.speed_task and self.speed_task.isRunning():
            self.stop_speed_test()
        if self.image_task and self.image_task.isRunning():
            self.stop_image_generation()

    def apply_theme(self, palette) -> None:
        if not hasattr(self, "stack"):
            return
        for label in self.findChildren(QLabel):
            if label.objectName() in ("chatAssistant", "chatUser", "chatError", "chatReasoning"):
                label.style().unpolish(label)
                label.style().polish(label)
        self._update_welcome()
