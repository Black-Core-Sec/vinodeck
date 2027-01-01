"""Converter page: turn local, Hugging Face or GGUF models into OpenVINO IR."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QProgressBar, QSpinBox, QVBoxLayout, QWidget)

from .. import config
from ..config import CONVERTER_CONTAINER_PREFIX
from ..converter import (TASK_OPTIONS, WEIGHT_FORMATS, ConversionError, ConversionJob, ConversionSource,
                         check_disk_space, converter_image_hint, create_job, default_model_name, job_status_text,
                         list_jobs, make_plan, parse_source, run_conversion, validate_source)
from ..converter_runtime import ConversionTask
from ..i18n import tr
from ..runtime import friendly_docker_error
from ..tasks import Task
from ..util import home_abbrev, shorten
from ..widgets import AppButton, Badge, Card, ToggleRow, make_label
from .base import BasePage, clear_layout, page_header


class ConverterPage(BasePage):
    def __init__(self, window):
        super().__init__(window)
        self.current_job: ConversionJob | None = None
        self.current_task: ConversionTask | None = None
        self.image_task: Task | None = None
        self.image_available: bool | None = None
        self._name_touched = False
        self._building = True
        self._build()
        self._building = False
        self._update_destination()
        self.refresh_recent()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.layout_root.addWidget(page_header(
            tr("Model converter"),
            tr("Convert a Hugging Face model, a local model folder or a GGUF file into OpenVINO IR for OVMS. "
               "Conversion runs in a separate Docker container and publishes the model atomically to your library."),
        )[0])

        # --- converter image ------------------------------------------------
        engine = Card(tr("Converter engine"), converter_image_hint(self.settings.converter_image))
        self.image_badge = Badge(tr("Checking…"), "muted")
        engine.add_header_widget(self.image_badge)
        self.btn_prepare = AppButton(tr("Prepare converter"), "primary", "download", slot=self.pull_image,
                                     icon_size=14)
        engine.add_header_widget(self.btn_prepare)
        self.image_status = make_label("", "faint", wrap=True)
        self.image_status.setStyleSheet("font-size: 11px;")
        engine.body.addWidget(self.image_status)
        self.layout_root.addWidget(engine)

        # --- source ---------------------------------------------------------
        source_card = Card(tr("Source model"),
                           tr("Paste a local folder or GGUF path, a Hugging Face repository link, or a direct HF "
                              "GGUF file link."))
        source_row = QHBoxLayout()
        source_row.setSpacing(8)
        self.source_edit = QLineEdit()
        self.source_edit.setObjectName("pathInput")
        self.source_edit.setPlaceholderText(
            tr("Local folder/GGUF path, org/model or https://huggingface.co/org/model"))
        self.source_edit.setClearButtonEnabled(True)
        self.source_edit.textChanged.connect(lambda _text: self.update_source_preview())
        source_row.addWidget(self.source_edit, 1)
        source_row.addWidget(AppButton(tr("Browse folder…"), "secondary", "folder", slot=self.browse_folder,
                                       icon_size=14))
        source_row.addWidget(AppButton(tr("Browse GGUF…"), "secondary", "file", slot=self.browse_gguf, icon_size=14))
        source_card.body.addLayout(source_row)

        detected = QHBoxLayout()
        detected.setSpacing(8)
        self.source_badge = Badge("", "muted")
        self.source_badge.hide()
        detected.addWidget(self.source_badge)
        self.source_hint = make_label("", "faint", wrap=True)
        self.source_hint.setStyleSheet("font-size: 11px;")
        detected.addWidget(self.source_hint, 1)
        source_card.body.addLayout(detected)
        self.gguf_warning = make_label(
            tr("GGUF weights are dequantized and re-quantized during conversion, so the output precision may differ "
               "from the original quantization. GGUF conversion supports text-generation LLM architectures."),
            "warnText", wrap=True)
        self.gguf_warning.setStyleSheet("font-size: 11px;")
        self.gguf_warning.hide()
        source_card.body.addWidget(self.gguf_warning)

        self.repo_file_widget = QWidget()
        self.repo_file_widget.setObjectName("transparent")
        repo_layout = QVBoxLayout(self.repo_file_widget)
        repo_layout.setContentsMargins(0, 0, 0, 0)
        repo_layout.setSpacing(4)
        repo_layout.addWidget(make_label(tr("File in repository (optional, for GGUF repositories)"), "faint"))
        self.repo_file_edit = QLineEdit()
        self.repo_file_edit.setObjectName("pathInput")
        self.repo_file_edit.setPlaceholderText(tr("For example model-Q4_K_M.gguf"))
        self.repo_file_edit.textChanged.connect(lambda _text: self._update_destination())
        self.repo_file_edit.textChanged.connect(lambda _text: self._update_gguf_warning())
        repo_layout.addWidget(self.repo_file_edit)
        self.repo_file_widget.hide()
        source_card.body.addWidget(self.repo_file_widget)
        self.layout_root.addWidget(source_card)

        # --- options --------------------------------------------------------
        options_card = Card(
            tr("Conversion options"),
            tr("Leave the task on Auto-detect unless the repository needs an explicit optimum-cli task. INT4 is "
               "recommended for chat models; choose INT8 or FP16 if a model does not support INT4."))
        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("pathInput")
        self.name_edit.setPlaceholderText(tr("Model folder name, for example Qwen3-8B-int4-ov"))
        self.name_edit.textEdited.connect(self._on_name_edited)
        self.name_edit.textChanged.connect(lambda _text: self._update_destination())
        options_card.body.addWidget(self._field(tr("Model name"), tr("Published as a folder in the local library; "
                                                                     "the -ov suffix is added automatically."),
                                                 self.name_edit))
        self.destination_label = make_label("", "mono", wrap=True, selectable=True)
        self.destination_label.setStyleSheet("font-size: 11px;")
        options_card.body.addWidget(self.destination_label)

        row = QHBoxLayout()
        row.setSpacing(14)
        self.task_combo = QComboBox()
        for value, label in TASK_OPTIONS:
            self.task_combo.addItem(tr(label), value)
        row.addWidget(self._field(tr("Task"), tr("Auto-detect reads the model pipeline from the source; override it "
                                                 "when the repository metadata is ambiguous."), self.task_combo), 1)
        self.format_combo = QComboBox()
        for value, label in WEIGHT_FORMATS:
            self.format_combo.addItem(tr(label), value)
        self.format_combo.currentIndexChanged.connect(lambda _index: self._sync_advanced())
        row.addWidget(self._field(tr("Weight format"), tr("Weight compression for the exported OpenVINO model."),
                                  self.format_combo), 1)
        options_card.body.addLayout(row)

        advanced = QHBoxLayout()
        advanced.setSpacing(14)
        self.group_spin = QSpinBox()
        self.group_spin.setRange(0, 256)
        self.group_spin.setSingleStep(32)
        self.group_spin.setSpecialValueText(tr("Auto"))
        self.group_spin.setValue(0)
        self.group_spin.setToolTip(tr("Group size for INT4/INT8 weight compression; 0 leaves the optimum-cli "
                                      "default."))
        advanced.addWidget(self._field(tr("Group size"), "", self.group_spin), 1)
        self.ratio_spin = QDoubleSpinBox()
        self.ratio_spin.setRange(0.0, 1.0)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setDecimals(2)
        self.ratio_spin.setSpecialValueText(tr("Auto"))
        self.ratio_spin.setValue(0.0)
        self.ratio_spin.setToolTip(tr("Fraction of layers to compress with INT4 (0–1); 0 leaves the optimum-cli "
                                      "default."))
        advanced.addWidget(self._field(tr("INT4 ratio"), "", self.ratio_spin), 1)
        options_card.body.addLayout(advanced)
        self._sync_advanced()

        self.allow_pickle_toggle = ToggleRow(
            tr("Allow pickle weights (.bin)"),
            tr("Only for trusted legacy models that ship PyTorch .bin/.pt weights without safetensors. "
               "Pickle files can execute arbitrary code."),
            False,
        )
        options_card.body.addWidget(self.allow_pickle_toggle)

        self.error_label = make_label("", "warnText", wrap=True)
        self.error_label.setStyleSheet("font-size: 12px;")
        self.error_label.hide()
        options_card.body.addWidget(self.error_label)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.convert_button = AppButton(tr("Convert model"), "primary", "wand", slot=self.start_conversion,
                                        icon_size=15)
        action_row.addWidget(self.convert_button)
        self.cancel_button = AppButton(tr("Cancel"), "danger", "stop", slot=self.cancel_conversion, icon_size=14)
        self.cancel_button.hide()
        action_row.addWidget(self.cancel_button)
        action_row.addStretch(1)
        options_card.body.addLayout(action_row)
        self.layout_root.addWidget(options_card)

        # --- current job ----------------------------------------------------
        job_card = Card(tr("Current conversion"))
        self.job_badge = Badge(tr("Idle"), "muted")
        job_card.add_header_widget(self.job_badge)
        self.job_empty = make_label(tr("No conversion is running. Choose a source above and press “Convert model”."),
                                    "faint", wrap=True)
        job_card.body.addWidget(self.job_empty)
        self.job_panel = QWidget()
        self.job_panel.setObjectName("transparent")
        job_layout = QVBoxLayout(self.job_panel)
        job_layout.setContentsMargins(0, 0, 0, 0)
        job_layout.setSpacing(8)
        self.job_title = QLabel("")
        self.job_title.setStyleSheet("font-weight: 600; font-size: 13px;")
        job_layout.addWidget(self.job_title)
        self.job_progress = QProgressBar()
        self.job_progress.setRange(0, 100)
        self.job_progress.setValue(0)
        job_layout.addWidget(self.job_progress)
        self.job_log = QPlainTextEdit()
        self.job_log.setReadOnly(True)
        self.job_log.setMaximumHeight(170)
        self.job_log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.job_log.document().setMaximumBlockCount(400)
        job_layout.addWidget(self.job_log)
        job_buttons = QHBoxLayout()
        job_buttons.setSpacing(8)
        self.btn_open_result = AppButton(tr("Open folder"), "secondary", "folder", slot=self.open_result,
                                         icon_size=14)
        self.btn_open_result.hide()
        job_buttons.addWidget(self.btn_open_result)
        self.btn_add_server = AppButton(tr("Add to server"), "primary", "play", slot=self.add_to_server,
                                        icon_size=14)
        self.btn_add_server.hide()
        job_buttons.addWidget(self.btn_add_server)
        job_buttons.addStretch(1)
        job_layout.addLayout(job_buttons)
        self.job_panel.hide()
        job_card.body.addWidget(self.job_panel)
        self.layout_root.addWidget(job_card)

        # --- recent jobs ----------------------------------------------------
        recent_card = Card(tr("Recent conversions"),
                           tr("Job state and logs are kept in the VinoDeck data folder after a restart. "
                              "Incomplete temporary folders never appear in the library."))
        self.recent_layout = QVBoxLayout()
        self.recent_layout.setSpacing(8)
        recent_card.body.addLayout(self.recent_layout)
        self.recent_empty = make_label(tr("No conversions yet."), "faint")
        recent_card.body.addWidget(self.recent_empty)
        self.layout_root.addWidget(recent_card)
        self.layout_root.addStretch(1)

    @staticmethod
    def _field(title: str, hint: str, control: QWidget) -> QWidget:
        box = QWidget()
        box.setObjectName("transparent")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        label = QLabel(title)
        label.setStyleSheet("font-weight: 600; font-size: 12px;")
        layout.addWidget(label)
        if hint:
            hint_label = make_label(hint, "faint", wrap=True)
            hint_label.setStyleSheet("font-size: 11px;")
            layout.addWidget(hint_label)
        layout.addWidget(control)
        return box

    # ------------------------------------------------------------- source state
    def browse_folder(self) -> None:
        start = self.settings.models_dir if Path(self.settings.models_dir).is_dir() else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, tr("Choose a model folder"), start)
        if chosen:
            self.source_edit.setText(chosen)

    def browse_gguf(self) -> None:
        chosen, _filter = QFileDialog.getOpenFileName(self, tr("Choose a GGUF file"), str(Path.home()),
                                                      tr("GGUF files (*.gguf);;All files (*)"))
        if chosen:
            self.source_edit.setText(chosen)

    def update_source_preview(self) -> None:
        if self._building:
            return
        text = self.source_edit.text().strip()
        self.error_label.hide()
        self.repo_file_widget.setVisible(False)
        if not text:
            self.source_badge.hide()
            self.source_hint.setText("")
            self.gguf_warning.hide()
            self._update_destination()
            return
        try:
            source = parse_source(text)
        except ConversionError as exc:
            self.source_badge.set(tr("Not recognized"), "red")
            self.source_badge.show()
            self.source_hint.setText(str(exc))
            self.gguf_warning.hide()
            self._update_destination()
            return
        labels = {
            "folder": (tr("Local folder"), "teal"),
            "gguf": (tr("Local GGUF"), "amber"),
            "hf_repo": (tr("Hugging Face repository"), "blue"),
            "hf_file": (tr("Hugging Face GGUF file"), "blue"),
        }
        label, tone = labels.get(source.kind, (tr("Source"), "muted"))
        self.source_badge.set(label, tone)
        self.source_badge.show()
        try:
            validate_source(source)
        except ConversionError as exc:
            self.source_hint.setText(str(exc))
        else:
            self.source_hint.setText(self._source_description(source))
        self.repo_file_widget.setVisible(source.kind == "hf_repo")
        self._update_gguf_warning(source)
        if not self._name_touched:
            try:
                self.name_edit.blockSignals(True)
                self.name_edit.setText(default_model_name(source))
            except ConversionError:
                pass
            finally:
                self.name_edit.blockSignals(False)
        self._update_destination()

    def _update_gguf_warning(self, source: ConversionSource | None = None) -> None:
        if not hasattr(self, "gguf_warning"):
            return
        if source is None:
            try:
                source = parse_source(self.source_edit.text().strip())
            except ConversionError:
                self.gguf_warning.hide()
                return
        repo_file = self.repo_file_edit.text().strip() if source.kind == "hf_repo" else ""
        is_gguf = source.kind in ("gguf", "hf_file") or repo_file.lower().endswith(".gguf")
        self.gguf_warning.setVisible(is_gguf)

    @staticmethod
    def _source_description(source: ConversionSource) -> str:
        if source.kind == "folder":
            return source.path
        if source.kind == "gguf":
            return source.path
        if source.kind == "hf_file":
            return f"{source.repo_id}/{source.filename}"
        suffix = f" @ {source.revision}" if source.revision else ""
        subfolder = f" / {source.subfolder}" if source.subfolder else ""
        return f"{source.repo_id}{suffix}{subfolder}"

    def _on_name_edited(self, _text: str) -> None:
        self._name_touched = True

    def _update_destination(self) -> None:
        raw_name = self.name_edit.text().strip() if hasattr(self, "name_edit") else ""
        if not raw_name:
            self.destination_label.setText(tr("Output: {path}").format(
                path=home_abbrev(str(Path(self.settings.models_dir) / "OpenVINO"))))
            return
        try:
            from ..converter import normalize_model_name

            name = normalize_model_name(raw_name)
        except ConversionError:
            name = raw_name
        destination = Path(self.settings.models_dir) / "OpenVINO" / name
        self.destination_label.setText(tr("Output: {path}").format(path=home_abbrev(str(destination))))

    def _sync_advanced(self) -> None:
        is_quantized = self.format_combo.currentData() in ("int4", "int8")
        self.group_spin.setEnabled(is_quantized)
        self.ratio_spin.setEnabled(self.format_combo.currentData() == "int4")

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()
        self.window.toast(message)

    def _clear_error(self) -> None:
        self.error_label.setText("")
        self.error_label.hide()

    # ------------------------------------------------------------- image status
    def on_show(self) -> None:
        self.refresh_recent()
        self.check_image()

    def check_image(self) -> None:
        if self.image_task and self.image_task.isRunning():
            return
        image = self.settings.converter_image
        self.image_available = None
        self._update_image_ui()
        runtime = self.runtime

        def job(_task: Task) -> bool:
            return bool(runtime.image_exists(image))

        task = Task("_converter-image-check", job)
        self.image_task = task
        self.window.run_task(task)

    def _update_image_ui(self) -> None:
        image = self.settings.converter_image
        pulling = bool(self.image_task and self.image_task.isRunning() and self.image_task.title == "converter-image-pull")
        self.btn_prepare.setEnabled(not pulling)
        self.btn_prepare.setText(tr("Pulling…") if pulling else tr("Prepare converter"))
        if self.image_available is True:
            self.image_badge.set(tr("Image ready"), "green")
            self.image_badge.show()
            self.image_status.setText(tr("“{image}” is available locally.").format(image=image))
        elif self.image_available is False:
            self.image_badge.set(tr("Not pulled yet"), "amber")
            self.image_badge.show()
            self.image_status.setText(
                tr("The converter image is not in the local image store. Press “Prepare converter” to pull it; "
                   "the first download is large because it contains PyTorch CPU, optimum-cli and OpenVINO."))
        else:
            self.image_badge.set(tr("Checking…"), "muted")
            self.image_badge.show()
            self.image_status.setText(tr("Checking whether “{image}” is available locally…").format(image=image))

    def pull_image(self) -> None:
        if self.image_task and self.image_task.isRunning():
            if self.image_task.title == "converter-image-pull":
                self.window.toast(tr("The converter image is already being pulled"))
            return
        image = self.settings.converter_image
        runtime = self.runtime
        self.window.log(tr("Pulling converter image {image}…").format(image=image), "head")
        self.image_badge.set(tr("Pulling…"), "amber")
        self.image_badge.show()
        self.image_status.setText(tr("Pulling “{image}”… this can take a while on the first run.").format(image=image))

        def job(t: Task) -> bool:
            cmd = runtime.base_cmd() + ["pull", image]
            tail: list[str] = []

            def on_line(line: str) -> None:
                stripped = line.strip()
                if not stripped:
                    return
                tail.append(stripped)
                if len(tail) > 8:
                    tail.pop(0)
                t.write("  " + stripped, "dl")
                if any(word in stripped.lower() for word in ("downloading", "extracting", "pulling", "verifying",
                                                             "waiting", "already exists")):
                    t.message.emit(stripped, "dl")

            rc = t.run_cmd(cmd, on_line=on_line)
            if t.cancelled():
                raise RuntimeError(tr("Cancelled"))
            if rc != 0:
                raw = tail[-1] if tail else ""
                friendly = friendly_docker_error("\n".join(tail))
                if friendly == tr("Docker command failed."):
                    message = raw or friendly
                elif raw and raw not in friendly:
                    message = f"{friendly} ({raw})"
                else:
                    message = friendly
                raise RuntimeError(message)
            return True

        task = Task("converter-image-pull", job)
        task.message.connect(self._on_image_pull_message)
        self.image_task = task
        self.window.run_task(task)
        self._update_image_ui()

    def _on_image_pull_message(self, text: str, level: str) -> None:
        if level == "dl":
            self.image_status.setText(text)

    # ------------------------------------------------------------- conversion
    def start_conversion(self) -> None:
        if self.current_task and self.current_task.isRunning():
            self.window.toast(tr("A conversion is already running"))
            return
        if self.image_available is False:
            self._show_error(tr("Prepare the converter image first: press “Prepare converter”."))
            return
        text = self.source_edit.text().strip()
        try:
            source = parse_source(text)
            repo_file = self.repo_file_edit.text().strip() if source.kind == "hf_repo" else ""
            model_name = self.name_edit.text().strip() or default_model_name(source)
            plan = make_plan(
                source, model_name,
                task=str(self.task_combo.currentData() or ""),
                weight_format=str(self.format_combo.currentData() or "int4"),
                group_size=int(self.group_spin.value()),
                ratio=float(self.ratio_spin.value()),
                file=repo_file,
                allow_pickle=bool(self.allow_pickle_toggle.isChecked()),
            )
            space_warning = check_disk_space(self.settings.models_dir)
            job = create_job(plan, self.settings.models_dir)
        except ConversionError as exc:
            self._show_error(str(exc))
            return
        self._clear_error()
        self.current_job = job
        self._clear_job_panel()
        self.job_empty.hide()
        self.job_panel.show()
        self.job_title.setText(job.model_name)
        self.job_badge.set(tr("Running…"), "amber")
        self.job_progress.setValue(0)
        self.job_log.clear()
        self.job_log.appendPlainText(tr("Preparing conversion of {name}…").format(name=job.model_name))
        if space_warning:
            self.job_log.appendPlainText(space_warning)
            self.window.log(space_warning, "warn")
            self.window.toast(space_warning)
        if self.window.server_status.state in ("running", "starting"):
            warning = tr("The server is running. Conversion can temporarily use extra CPU, memory and disk space.")
            self.job_log.appendPlainText(warning)
            self.window.log(warning, "warn")
        self.cancel_button.show()
        self.cancel_button.setEnabled(True)
        self.convert_button.setEnabled(False)
        self.btn_open_result.hide()
        self.btn_add_server.hide()

        runtime = self.runtime
        container_name = f"{CONVERTER_CONTAINER_PREFIX}-{job.id}"

        def job_function(t: Task):
            return run_conversion(t, runtime, self.settings, job)

        task = ConversionTask(job_function, runtime, container_name)
        task.message.connect(self._append_job_log)
        task.progress.connect(self.job_progress.setValue)
        self.current_task = task
        self.window.run_task(task)

    def _append_job_log(self, text: str, level: str = "info") -> None:
        if level == "dl":
            return
        self.job_log.appendPlainText(text)

    def cancel_conversion(self) -> None:
        if self.current_task and self.current_task.isRunning():
            self.cancel_button.setEnabled(False)
            self.job_log.appendPlainText(tr("Cancelling…"))
            self.current_task.cancel()

    def _clear_job_panel(self) -> None:
        self.job_log.clear()
        self.btn_open_result.hide()
        self.btn_add_server.hide()

    def _set_job_badge(self, text: str, tone: str) -> None:
        self.job_badge.set(text, tone)
        self.job_badge.show()

    def on_task_finished(self, task: Task, ok: bool) -> None:
        if task.title == "_converter-image-check":
            if self.image_task is task:
                self.image_task = None
            self.image_available = bool(task.result) if ok else False
            self._update_image_ui()
            return
        if task.title == "converter-image-pull":
            if self.image_task is task:
                self.image_task = None
            self.image_available = bool(ok)
            self._update_image_ui()
            if ok:
                self.window.toast(tr("Converter image is ready"))
                self.window.log(tr("Converter image pulled"), "ok")
            else:
                error = task.error or tr("Could not pull the converter image")
                hint = tr("Make sure the image is published for this version of VinoDeck, or build it "
                          "locally with containers/converter/build.sh and set it in Settings.")
                self.image_badge.set(tr("Pull failed"), "red")
                self.image_badge.show()
                self.image_status.setText(f"{error}\n{hint}")
                self.window.toast(error)
            return
        if task.title != "convert-model":
            return
        self.current_task = None
        self.cancel_button.hide()
        self.convert_button.setEnabled(True)
        job = self.current_job
        if job is not None:
            from ..converter import load_job

            stored = load_job(job.id)
            if stored is not None:
                job = stored
                self.current_job = job
        if ok and job is not None:
            self.job_progress.setValue(100)
            self._set_job_badge(tr("Done"), "green")
            self.job_log.appendPlainText(tr("Done: {path}").format(path=job.destination))
            self.btn_open_result.show()
            self.btn_add_server.show()
            self.window.toast(tr("Model converted"))
            self.window.log(tr("Converted model: {path}").format(path=job.destination), "ok")
            self._refresh_library()
        else:
            status = job.status if job is not None else "failed"
            error = task.error or (job.error if job is not None else "") or tr("Conversion failed")
            if status == "cancelled" or error == tr("Cancelled"):
                self._set_job_badge(tr("Cancelled"), "muted")
            else:
                self._set_job_badge(tr("Failed"), "red")
            self.job_log.appendPlainText(error)
            self.window.toast(error)
            self.window.log(error, "err")
        self.refresh_recent()

    def _refresh_library(self) -> None:
        library = self.window.pages.get("library")
        if library is not None and hasattr(library, "refresh"):
            library.refresh(announce=False)
        server = self.window.pages.get("server")
        if server is not None and hasattr(server, "refresh_local_models"):
            server.refresh_local_models()

    def open_result(self) -> None:
        if not self.current_job:
            return
        folder = Path(self.current_job.models_dir) / self.current_job.destination
        self.window.open_path(str(folder))

    def add_to_server(self) -> None:
        if not self.current_job:
            return
        rel_path = self.current_job.destination
        if any(row["path"] == rel_path for row in self.settings.rows):
            self.window.toast(tr("This model is already in the deployment"))
        else:
            mode = str(self.window.hardware_info.recommended_mode())
            self.settings.add_row(rel_path, mode)
            self.settings.save()
            server = self.window.pages.get("server")
            if server is not None and hasattr(server, "refresh_local_models"):
                server.refresh_local_models()
            self.window.toast(tr("Added to the server deployment"))
            self.window.log(tr("Added {path} to the deployment ({mode})").format(path=rel_path, mode=mode), "info")
        self.window.show_page("server")

    # ------------------------------------------------------------- recent list
    def refresh_recent(self) -> None:
        if not hasattr(self, "recent_layout"):
            return
        clear_layout(self.recent_layout)
        jobs = list_jobs(limit=8)
        self.recent_empty.setVisible(not jobs)
        for job in jobs:
            row = QFrame()
            row.setProperty("rowCard", True)
            layout = QHBoxLayout(row)
            layout.setContentsMargins(12, 9, 10, 9)
            layout.setSpacing(10)
            text_col = QVBoxLayout()
            text_col.setSpacing(2)
            title = QLabel(job.model_name)
            title.setStyleSheet("font-weight: 600;")
            text_col.addWidget(title)
            source = job.source_obj()
            caption = source.raw if source.raw else job.destination
            sub = make_label(shorten(caption, 110), "faint")
            sub.setStyleSheet("font-size: 11px;")
            text_col.addWidget(sub)
            status_label = make_label(job_status_text(job), "muted", wrap=True)
            status_label.setStyleSheet("font-size: 11px;")
            text_col.addWidget(status_label)
            layout.addLayout(text_col, 1)
            if job.status == "done":
                layout.addWidget(AppButton(tr("Open folder"), "ghost", "folder",
                                           slot=lambda _checked=False, j=job: self.window.open_path(
                                               str(Path(j.models_dir) / j.destination)), icon_size=13))
            self.recent_layout.addWidget(row)

    # --------------------------------------------------------------- lifecycle
    def shutdown(self) -> None:
        if self.current_task and self.current_task.isRunning():
            self.current_task.cancel()
        if self.image_task and self.image_task.isRunning():
            self.image_task.cancel()
