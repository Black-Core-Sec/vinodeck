"""Per-model OpenVINO options dialog: speculative decoding (MTP/DFlash/EAGLE3), KV cache, parsers."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy,
                               QSpinBox, QVBoxLayout, QWidget)

from ..capabilities import detect_draft_strategy
from ..i18n import tr
from ..model_options import (BATCHED_TOKEN_PRESETS, DEFAULT_MAX_NUM_BATCHED_TOKENS, DEFAULT_MODEL_OPTIONS,
                             DRAFT_DEVICES, KV_CACHE_PRECISIONS, PIPELINE_TYPES, REASONING_PARSERS, TOOL_PARSERS,
                             compact_model_options, draft_folder_ready, has_mtp_head, normalize_model_options)
from ..models import is_within
from ..widgets import AppButton, ToggleRow, apply_theme_tree, capability_badges_widget, make_label
from .base import divider

DRAFT_STRATEGY_LABELS = {"mtp": "MTP", "dflash": "DFlash", "eagle3": "EAGLE3", "fast_draft": "Fast Draft"}


class ModelOptionsDialog(QDialog):
    """Edit OpenVINO generation features for one deployment row."""

    def __init__(self, parent, *, model_path: str, category: str = "", options: dict | None = None,
                 local_models: list[str] | None = None, models_dir: str = "",
                 capabilities=None):
        super().__init__(parent)
        self.model_path = model_path
        self.models_dir = models_dir
        self.capabilities = capabilities
        self._result: dict | None = None
        self.setWindowTitle(tr("OpenVINO options"))
        self.setModal(True)
        self.resize(680, 780)
        self.setMinimumWidth(620)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(12)

        heading = QLabel(model_path)
        heading.setObjectName("cardTitle")
        heading.setWordWrap(True)
        outer.addWidget(heading)
        if category:
            outer.addWidget(make_label(tr("Generation features apply to this model in the deployment. "
                                          "Restart the server to apply changes."), "muted", wrap=True))
        if capabilities is not None and capabilities.has_badges():
            outer.addWidget(capability_badges_widget(capabilities))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("transparent")
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(14)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        # --- speculative decoding -------------------------------------------
        spec_card, spec_layout = self._section(
            tr("Speculative decoding"),
            tr("Draft tokens in parallel and verify them with the main model. OVMS auto-detects MTP, DFlash, "
               "EAGLE3, DSpark and Fast Draft from the files; no strategy switch is needed."))
        self.spec_combo = QComboBox()
        self.spec_combo.addItem(tr("Off — standard decoding"), "off")
        self.spec_combo.addItem(tr("MTP — built-in Multi-Token Prediction head"), "mtp")
        self.spec_combo.addItem(tr("Draft model — DFlash / EAGLE3 / Fast Draft"), "draft")
        self.spec_combo.setMinimumWidth(330)
        spec_layout.addWidget(self._row(
            tr("Mode"),
            tr("MTP uses a prediction head bundled with the model. DFlash and other strategies use a separate "
               "exported OpenVINO draft model folder."),
            self.spec_combo))
        self.spec_hint = make_label("", "faint", wrap=True)
        self.spec_hint.setStyleSheet("font-size: 11px;")
        spec_layout.addWidget(self.spec_hint)
        spec_layout.addWidget(divider())

        self.draft_combo = QComboBox()
        self.draft_combo.setEditable(True)
        self.draft_combo.setMinimumWidth(330)
        candidates = [p for p in (local_models or []) if p != model_path]
        for rel in candidates:
            self.draft_combo.addItem(rel)
        self.draft_combo.lineEdit().setPlaceholderText(tr("Local folder, e.g. OpenVINO/qwen3-dflash-int4-ov"))
        self.draft_row = self._row(
            tr("Draft model"),
            tr("Folder from the local library with the exported draft model (openvino_model.xml). "
               "For DFlash use the matching draft export for this target model."),
            self.draft_combo)
        spec_layout.addWidget(self.draft_row)

        self.draft_device_combo = QComboBox()
        self.draft_device_combo.addItem(tr("Same as main model"), "")
        for device in DRAFT_DEVICES[1:]:
            self.draft_device_combo.addItem(device, device)
        self.spec_device_row = self._row(
            tr("Draft device"),
            tr("Where to run the draft model. Leaving it on the main device avoids copying the draft model."),
            self.draft_device_combo)
        spec_layout.addWidget(self.spec_device_row)
        body.addWidget(spec_card)

        # --- KV cache and batching ------------------------------------------
        kv_card, kv_layout = self._section(
            tr("KV cache and batching"),
            tr("Continuous batching and KV cache tuning for text generation. Leave values at default unless "
               "you are optimizing for memory or throughput."))
        self.kv_combo = QComboBox()
        kv_items = [("", tr("Model default (f16)")),
                    ("u8", "u8 — " + tr("~2× smaller KV cache")),
                    ("u4", "u4 — " + tr("INT4 KV cache (experimental, OpenVINO 2026.2+)"))]
        for value, label in kv_items:
            self.kv_combo.addItem(label, value)
        kv_layout.addWidget(self._row(
            tr("KV cache precision"),
            tr("u8 stores the KV cache in 8-bit and lowers memory use on Intel GPU and CPU. "
               "u4 needs a recent OpenVINO build and compatible models."),
            self.kv_combo))
        kv_layout.addWidget(divider())
        self.toggle_prefix = ToggleRow(
            tr("Prefix caching"),
            tr("Reuse the KV cache of a shared prompt prefix across requests (OVMS default: on)."))
        kv_layout.addWidget(self.toggle_prefix)
        kv_layout.addWidget(divider())
        self.toggle_split = ToggleRow(
            tr("Dynamic split fuse"),
            tr("Split long prompts into chunks and fuse them with running requests (OVMS default: on)."))
        kv_layout.addWidget(self.toggle_split)
        kv_layout.addWidget(divider())

        self.max_seqs_spin = self._spin(0, 4096, tr("Auto (256)"))
        kv_layout.addWidget(self._row(
            tr("Max concurrent sequences"),
            tr("Maximum number of sequences processed together in one batch."), self.max_seqs_spin))
        self.batched_combo = QComboBox()
        self.batched_combo.setMinimumWidth(140)
        for value in BATCHED_TOKEN_PRESETS:
            label = (tr("{n} (default)").format(n=value) if value == DEFAULT_MAX_NUM_BATCHED_TOKENS
                     else str(value))
            self.batched_combo.addItem(label, value)
        kv_layout.addWidget(self._row(
            tr("Max batched tokens"),
            tr("Maximum number of tokens processed in one scheduler iteration. Must cover the longest prompt: "
               "coding agents often send 10k+ tokens, while the raw OVMS default is only 256."),
            self.batched_combo))
        self.cache_spin = self._spin(0, 1024, tr("Dynamic"))
        self.cache_spin.setSuffix(" GB")
        kv_layout.addWidget(self._row(
            tr("KV cache size"),
            tr("Fixed KV cache size in GB. Dynamic (0) allocates memory as needed."), self.cache_spin))
        body.addWidget(kv_card)

        # --- parsers and tools ----------------------------------------------
        parsers_card, parsers_layout = self._section(
            tr("Reasoning and tool parsing"),
            tr("OVMS can split reasoning from the final answer and extract OpenAI-style tool calls from "
               "model output. Auto-detection uses the model chat template."))
        self.reasoning_combo = QComboBox()
        for value in REASONING_PARSERS:
            label = { "": tr("Auto-detect from chat template"), "none": tr("Disabled (raw text)") }.get(value, value)
            self.reasoning_combo.addItem(label, value)
        parsers_layout.addWidget(self._row(
            tr("Reasoning parser"),
            tr("Extracts reasoning_content from thinking models (for example Qwen3, gpt-oss, Gemma 4)."),
            self.reasoning_combo))
        self.tool_combo = QComboBox()
        for value in TOOL_PARSERS:
            label = { "": tr("Auto-detect from chat template"), "none": tr("Disabled (raw text)") }.get(value, value)
            self.tool_combo.addItem(label, value)
        parsers_layout.addWidget(self._row(
            tr("Tool parser"),
            tr("Extracts tool_calls from model output (Llama 3, Hermes 3, Mistral, Qwen3-Coder and others)."),
            self.tool_combo))
        parsers_layout.addWidget(divider())
        self.toggle_tool_guided = ToggleRow(
            tr("Guided tool generation"),
            tr("Constrain generation to the provided tool schema. Requires a tool parser."))
        parsers_layout.addWidget(self.toggle_tool_guided)
        body.addWidget(parsers_card)

        # --- MoE and pipeline -------------------------------------------------
        moe_card, moe_layout = self._section(
            tr("Mixture-of-Experts and pipeline"),
            tr("Offload MoE expert weights to disk to fit large sparse models into memory, or force a "
               "specific OpenVINO GenAI pipeline type."))
        self.moe_spin = self._spin(0, 100, tr("Disabled"))
        self.moe_spin.setSuffix(" %")
        moe_layout.addWidget(self._row(
            tr("Offload MoE experts to disk"),
            tr("Percentage of MoE expert weights kept on disk (0–100). Requires a compatible MoE model "
               "and the Intel GPU plugin."), self.moe_spin))
        self.pipeline_combo = QComboBox()
        for value in PIPELINE_TYPES:
            label = value or tr("Auto-detect")
            self.pipeline_combo.addItem(label, value)
        moe_layout.addWidget(self._row(
            tr("Pipeline type"),
            tr("OpenVINO GenAI pipeline: LM / VLM stateful or continuous batching (LM_CB, VLM_CB), or OMNI."),
            self.pipeline_combo))
        body.addWidget(moe_card)
        body.addStretch(1)

        # --- error + actions --------------------------------------------------
        self.error_label = make_label("", "errorText", wrap=True)
        self.error_label.hide()
        outer.addWidget(self.error_label)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addWidget(AppButton(tr("Reset to defaults"), "ghost", "rotate", slot=self._reset, icon_size=14))
        actions.addStretch(1)
        actions.addWidget(AppButton(tr("Cancel"), "secondary", slot=self.reject))
        actions.addWidget(AppButton(tr("Save"), "primary", "check", slot=self._save, icon_size=14))
        outer.addLayout(actions)

        self._populate(normalize_model_options(options))
        self.spec_combo.currentIndexChanged.connect(lambda _i: self._sync_spec_visibility())
        self.draft_combo.currentTextChanged.connect(lambda _t: self._sync_spec_visibility())
        self._sync_spec_visibility()
        palette = getattr(parent, "palette_obj", None)
        if palette is None and parent is not None:
            window = getattr(parent, "window", None)
            if callable(window):
                window = window()
            palette = getattr(window, "palette_obj", None)
        if palette is not None:
            apply_theme_tree(self, palette)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _section(title: str, subtitle: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 14px; font-weight: 700;")
        layout.addWidget(title_label)
        sub = make_label(subtitle, "muted", wrap=True)
        sub.setStyleSheet("font-size: 12px;")
        layout.addWidget(sub)
        return card, layout

    @staticmethod
    def _row(title: str, hint: str, control: QWidget) -> QWidget:
        row = QWidget()
        row.setObjectName("transparent")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        text = QVBoxLayout()
        text.setSpacing(2)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: 600;")
        text.addWidget(title_label)
        hint_label = make_label(hint, "faint", wrap=True)
        hint_label.setStyleSheet("font-size: 11px;")
        text.addWidget(hint_label)
        layout.addLayout(text, 1)
        control.setSizePolicy(control.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Fixed)
        layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    @staticmethod
    def _spin(minimum: int, maximum: int, special: str) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(minimum)
        if minimum == 0:
            spin.setSpecialValueText(special)
        spin.setFixedWidth(140)
        return spin

    @staticmethod
    def _select(combo: QComboBox, value) -> None:
        idx = combo.findData(value)
        if idx < 0 and combo.isEditable():
            combo.setEditText(str(value or ""))
        else:
            combo.setCurrentIndex(max(idx, 0))

    def _populate(self, options: dict) -> None:
        self._select(self.spec_combo, options["spec_mode"])
        self.draft_combo.setCurrentText(options["draft_path"])
        if options["draft_path"] and self.draft_combo.findText(options["draft_path"]) < 0:
            self.draft_combo.addItem(options["draft_path"])
            self.draft_combo.setCurrentText(options["draft_path"])
        self._select(self.draft_device_combo, options["draft_device"])
        self._select(self.kv_combo, options["kv_cache_precision"])
        self.toggle_prefix.set_checked_silent(options["prefix_caching"])
        self.toggle_split.set_checked_silent(options["dynamic_split_fuse"])
        self.max_seqs_spin.setValue(int(options["max_num_seqs"]))
        batched = int(options["max_num_batched_tokens"])
        if self.batched_combo.findData(batched) < 0:
            self.batched_combo.addItem(str(batched), batched)
        self._select(self.batched_combo, batched)
        self.cache_spin.setValue(int(options["cache_size"]))
        self._select(self.reasoning_combo, options["reasoning_parser"])
        self._select(self.tool_combo, options["tool_parser"])
        self.toggle_tool_guided.set_checked_silent(options["tool_guided_generation"])
        try:
            moe = int(round(float(options["offload_moe_ratio"]))) if options["offload_moe_ratio"] else 0
        except ValueError:
            moe = 0
        self.moe_spin.setValue(max(0, min(100, moe)))
        self._select(self.pipeline_combo, options["pipeline_type"])
        self.error_label.hide()

    def _sync_spec_visibility(self) -> None:
        mode = self.spec_combo.currentData() or "off"
        self.draft_row.setVisible(mode == "draft")
        self.spec_device_row.setVisible(mode != "off")
        if mode == "mtp":
            if has_mtp_head(self.models_dir, self.model_path):
                self.spec_hint.setText(tr("MTP: this model ships a built-in prediction head (openvino_mtp_model.xml). "
                                          "No extra draft model is needed; OVMS 2026.5+ runs it automatically."))
            else:
                self.spec_hint.setText(tr("MTP needs openvino_mtp_model.xml in the model folder, but this model "
                                          "does not have it. Choose another export or use a draft model."))
        elif mode == "draft":
            draft_path = self.draft_combo.currentText().strip()
            strategy = ""
            if draft_path and self.models_dir:
                strategy = detect_draft_strategy(Path(self.models_dir) / draft_path)
            if strategy:
                label = DRAFT_STRATEGY_LABELS.get(strategy, strategy)
                self.spec_hint.setText(tr("Detected draft strategy: {strategy}. OVMS picks the strategy from the "
                                          "model files. Request parameters (num_assistant_tokens) are set in the "
                                          "Playground.").format(strategy=label))
            else:
                self.spec_hint.setText(tr("Select a local draft model folder. DFlash uses a dedicated draft export for "
                                          "this target model; EAGLE3 uses a head; Fast Draft uses a small LLM. "
                                          "OVMS detects the strategy from the model files. Request parameters "
                                          "(num_assistant_tokens) are set in the Playground."))
        else:
            self.spec_hint.setText(tr("One token per model pass. Speculative decoding is off for this model."))

    def _reset(self) -> None:
        self._populate(normalize_model_options(DEFAULT_MODEL_OPTIONS))

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def collect_options(self) -> dict:
        return normalize_model_options({
            "spec_mode": self.spec_combo.currentData(),
            "draft_path": self.draft_combo.currentText().strip(),
            "draft_device": self.draft_device_combo.currentData(),
            "kv_cache_precision": self.kv_combo.currentData(),
            "prefix_caching": self.toggle_prefix.isChecked(),
            "dynamic_split_fuse": self.toggle_split.isChecked(),
            "max_num_seqs": self.max_seqs_spin.value(),
            "max_num_batched_tokens": int(self.batched_combo.currentData() or DEFAULT_MAX_NUM_BATCHED_TOKENS),
            "cache_size": self.cache_spin.value(),
            "reasoning_parser": self.reasoning_combo.currentData(),
            "tool_parser": self.tool_combo.currentData(),
            "tool_guided_generation": self.toggle_tool_guided.isChecked(),
            "offload_moe_ratio": str(self.moe_spin.value()) if self.moe_spin.value() > 0 else "",
            "pipeline_type": self.pipeline_combo.currentData(),
        })

    def _save(self) -> None:
        options = self.collect_options()
        if options["spec_mode"] == "draft":
            draft = options["draft_path"]
            if not draft:
                self._show_error(tr("Choose a draft model folder for {model}.").format(model=self.model_path))
                return
            if draft == self.model_path:
                self._show_error(tr("The draft model must be a separate folder from {model}. Use MTP for a "
                                    "built-in prediction head.").format(model=self.model_path))
                return
            folder = Path(self.models_dir) / draft
            if not is_within(self.models_dir, folder) or not folder.is_dir():
                self._show_error(tr("Draft model folder not found: {path}").format(path=draft))
                return
            if not draft_folder_ready(folder):
                self._show_error(tr("The draft model folder {path} has no openvino_model.xml.").format(path=draft))
                return
        elif options["spec_mode"] == "mtp":
            if not has_mtp_head(self.models_dir, self.model_path):
                self._show_error(tr("MTP is not available for {model}: openvino_mtp_model.xml was not found "
                                    "in its folder.").format(model=self.model_path))
                return
        self._result = compact_model_options(options)
        self.accept()

    def result_options(self) -> dict:
        return dict(self._result or {})

    def apply_theme(self, palette) -> None:
        if palette is not None:
            apply_theme_tree(self, palette)
