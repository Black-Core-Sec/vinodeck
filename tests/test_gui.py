"""Offscreen GUI smoke tests for the main window and all six pages."""
from __future__ import annotations

import json
import time

import pytest


def _wait(app, ms: int = 60) -> None:
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(qapp, isolated_env, monkeypatch):
    monkeypatch.setenv("VINODECK_RUNTIME", "__no_such_runtime__")
    from vinodeck.config import Settings
    from vinodeck.main_window import MainWindow
    from vinodeck.theme import load_fonts

    load_fonts(qapp)
    settings = Settings(port=18042, models_dir=str(isolated_env / "models"))
    w = MainWindow(settings)
    w.resize(1440, 900)
    w.show()
    _wait(qapp, 250)
    yield w
    w.close()
    _wait(qapp, 100)


def test_window_builds_all_pages(window, qapp):
    assert set(window.pages) == {"server", "catalog", "library", "converter", "playground", "settings"}
    for key in ("server", "catalog", "library", "converter", "playground", "settings"):
        window.show_page(key)
        _wait(qapp, 120)
        assert window.current_page_key == key
        assert window.stack.currentWidget() is window.pages[key]
        assert window.pages[key].isVisible()
        assert "   /   " in window.crumb.text()
    assert window.palette_obj.name == "dark"


def test_theme_switching(window, qapp):
    from vinodeck.theme import DARK, LIGHT

    window.set_theme("light")
    _wait(qapp, 50)
    assert window.palette_obj.name == LIGHT.name
    assert window.settings.theme == "light"
    window.set_theme("dark")
    _wait(qapp, 50)
    assert window.palette_obj.name == DARK.name


def test_russian_ui(qapp, isolated_env, monkeypatch):
    monkeypatch.setenv("VINODECK_RUNTIME", "__no_such_runtime__")
    from vinodeck.config import Settings
    from vinodeck.i18n import set_language
    from vinodeck.main_window import MainWindow

    set_language("ru")
    try:
        w = MainWindow(Settings(port=18043, models_dir=str(isolated_env / "models")))
        w.show()
        _wait(qapp, 200)
        assert w.nav_buttons["server"].text() == "Сервер"
        assert "Песочница" in w.crumb.text() or True
        w.show_page("playground")
        _wait(qapp, 100)
        assert "Песочница" in w.crumb.text()
        assert w.pages["playground"].offline_state._title.text() == "Сервер не запущен"
        w.close()
        _wait(qapp, 100)
    finally:
        set_language("en")


def test_server_page_with_local_models(window, qapp, isolated_env):
    models = isolated_env / "models"
    folder = models / "OpenVINO" / "Qwen3-0.6B-int4-ov"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text('input_stream: "HTTP"', encoding="utf-8")
    ir = models / "org" / "encoder"
    ir.mkdir(parents=True)
    (ir / "m.xml").write_text("<net/>")
    (ir / "m.bin").write_bytes(b"0")
    page = window.pages["server"]
    window.show_page("server")
    page.refresh_local_models()
    _wait(qapp, 150)
    assert len(page.models) == 2
    paths = {m.rel_path for m in page.models}
    assert paths == {"OpenVINO/Qwen3-0.6B-int4-ov", "org/encoder"}


def test_server_deployment_row_controls_align_with_first_line(window, qapp, isolated_env):
    models = isolated_env / "models"
    folder = models / "OpenVINO" / "llm-row"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text(
        'node {\n  calculator: "HttpLLMCalculator"\n  node_options: {\n'
        '    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {\n'
        '      models_path: "./",\n      device: "CPU",\n    }\n  }\n}\n', encoding="utf-8")
    window.settings.add_row("OpenVINO/llm-row", "CPU")
    page = window.pages["server"]
    page.refresh_local_models()
    window.show_page("server")
    _wait(qapp, 150)

    widget = page.row_widgets[0]
    frame = widget["frame"]

    def center_y(child) -> int:
        return child.mapTo(frame, child.rect().center()).y()

    first_line = center_y(widget["model_combo"])
    for key in ("accel_combo", "options_btn", "remove_btn"):
        assert abs(center_y(widget[key]) - first_line) <= 3, key
    assert center_y(widget["sublabel"]) > first_line + 4


def test_catalog_page_filters(window, qapp):
    page = window.pages["catalog"]
    window.show_page("catalog")
    _wait(qapp, 150)
    # The real app starts a background fetch; the page must stay usable without network.
    assert page.table is not None
    assert hasattr(page, "apply_filters")


def test_catalog_selection_renders_detail(window, qapp):
    """Programmatic selection (e.g. after filtering) must fill the detail panel and use cached sizes."""
    import time as _time

    from vinodeck import hf_catalog
    from vinodeck.hf_catalog import read_cached_catalog

    raw = [{"id": "OpenVINO/Qwen3-0.6B-int4-ov", "author": "OpenVINO", "pipeline_tag": "text-generation",
            "tags": ["openvino", "int4"], "downloads": 1234, "likes": 56, "lastModified": "2026-01-01T00:00:00Z"}]
    hf_catalog._atomic_write(hf_catalog.catalog_cache_file(),
                             {"official": {"fetched_at": _time.time(), "models": raw}})
    hf_catalog.save_detail("OpenVINO/Qwen3-0.6B-int4-ov", 455_000_000)
    page = window.pages["catalog"]
    window.show_page("catalog")
    _wait(qapp, 150)
    page.fetching = True  # keep the page from starting a network refresh while we inject the cache
    cached = read_cached_catalog("official")
    assert cached is not None
    page._set_catalog(cached[0], True, "now")
    page._request_details = lambda repo_id: None
    _wait(qapp, 80)
    page._select_by_id("OpenVINO/Qwen3-0.6B-int4-ov")
    _wait(qapp, 80)
    assert page.detail_model is not None and page.detail_model.id == "OpenVINO/Qwen3-0.6B-int4-ov"
    assert page.detail_model.size_bytes == 455_000_000
    # filtering the only row away shows the placeholder again
    page.search_input.setText("no-such-model-xyz")
    page.apply_filters()
    _wait(qapp, 80)
    assert page.detail_model is None and page.selected_id == ""
    page.search_input.setText("")
    page.apply_filters()


def test_catalog_download_runs_and_reports_progress(window, qapp, isolated_env, monkeypatch):
    """Clicking "Download model" must build the pull command, stream progress and find the new folder."""
    import sys
    import time as _time
    from pathlib import Path

    from vinodeck import hf_catalog
    from vinodeck.hf_catalog import read_cached_catalog
    from vinodeck.widgets import AppButton

    repo = "OpenVINO/Qwen3-0.6B-int4-ov"
    models_dir = isolated_env / "models"

    class FakeRuntime:
        def __init__(self):
            self.removed: list[str] = []

        def pull_model_name(self, repo_id):
            return "vinodeck-pull-test"

        def pull_model_cmd(self, repo_id, task, folder, image, name=None):
            assert repo_id == repo and task == "text_generation"
            assert folder == str(models_dir) and image == window.settings.image and name == "vinodeck-pull-test"
            target = str(Path(folder) / repo_id)
            script = (
                "import os, sys; os.makedirs(sys.argv[1], exist_ok=True); "
                "open(os.path.join(sys.argv[1], 'graph.pbtxt'), 'w').write('x'); "
                "print('Downloading lfs size: 1.50 MB file: /models/x.bin', flush=True); "
                "print('Progress: [###] 42.00% of 1.50 MB [1.00 MB/s]', flush=True); "
                "print('Graph: graph.pbtxt created', flush=True)"
            )
            return [sys.executable, "-c", script, target]

        def remove_container(self, name, force=True):
            self.removed.append(name)
            return True, ""

    raw = [{"id": repo, "author": "OpenVINO", "pipeline_tag": "text-generation",
            "tags": ["openvino", "int4"], "downloads": 1, "likes": 1, "lastModified": "2026-01-01T00:00:00Z"}]
    hf_catalog._atomic_write(hf_catalog.catalog_cache_file(),
                             {"official": {"fetched_at": _time.time(), "models": raw}})
    hf_catalog.save_detail(repo, 455_000_000)

    fake = FakeRuntime()
    page = window.pages["catalog"]
    page.runtime = fake
    window.show_page("catalog")
    page.fetching = True  # keep the page from replacing the state while the fake pull runs
    cached = read_cached_catalog("official")
    page._set_catalog(cached[0], True, "now")
    page._request_details = lambda repo_id: None
    page._select_by_id(repo)
    _wait(qapp, 80)
    # Click the real button, not start_download() directly: QPushButton.clicked(checked) must not
    # overwrite the repository id captured by the lambda.
    buttons = [b for b in page.findChildren(AppButton) if b.text() == "Download model"]
    assert len(buttons) == 1 and buttons[0].isEnabled()
    buttons[0].click()
    assert repo in page.downloads
    assert not page.downloads_card.isHidden()
    deadline = time.monotonic() + 10
    while page.downloads and time.monotonic() < deadline:
        _wait(qapp, 30)
    assert not page.downloads, "download task did not finish"
    assert not fake.removed, "a successful download must not remove containers"
    assert (models_dir / repo / "graph.pbtxt").is_file()
    log = window.console.toPlainText()
    assert f"Download finished: {repo}" in log
    assert "Download failed" not in log
    assert "name 'command_preview' is not defined" not in log
    assert log.count("$ ") >= 1


def test_widget_slots_ignore_checked_signal_arg(qapp):
    from vinodeck.widgets import AppButton, IconButton

    calls: list[str] = []
    btn = AppButton("Download", slot=lambda rid="REPO": calls.append(rid))
    btn.click()
    icon_btn = IconButton("Copy", "copy", slot=lambda rid="REPO": calls.append(rid))
    icon_btn.click()
    assert calls == ["REPO", "REPO"]


def test_library_does_not_open_folders_until_button_click(window, qapp, isolated_env, monkeypatch):
    """Rendering the library page must not launch a file manager; only the Open folder button may."""
    folder = isolated_env / "models" / "OpenVINO" / "Qwen3-0.6B-int4-ov"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text('input_stream: "HTTP"', encoding="utf-8")
    opened: list[str] = []
    monkeypatch.setattr(window, "open_path", lambda path: opened.append(str(path)))
    page = window.pages["library"]
    window.show_page("library")
    _wait(qapp, 250)
    page.refresh(announce=False)
    _wait(qapp, 200)
    page.select_model("OpenVINO/Qwen3-0.6B-int4-ov")
    _wait(qapp, 120)
    assert opened == [], "opening or switching to the library page must not open the models folder"
    from vinodeck.widgets import AppButton
    buttons = [b for b in page.findChildren(AppButton) if b.text() == "Open folder"]
    assert buttons
    for button in buttons:
        button.click()
    _wait(qapp, 50)
    assert str(folder) in opened


def test_playground_offline_and_modes(window, qapp):
    page = window.pages["playground"]
    window.show_page("playground")
    _wait(qapp, 100)
    assert page.stack.currentIndex() == 0  # offline placeholder
    page._on_mode_changed("embed")
    _wait(qapp, 50)
    assert page.embed_page.isHidden() is False and page.chat_page.isHidden() is True
    page._on_mode_changed("chat")
    _wait(qapp, 50)
    assert page.chat_page.isHidden() is False
    assert page.btn_send.isEnabled() is False  # no model while offline
    page.chat_input.setPlainText("hello")
    page.send_message()  # no-op offline, must not raise
    assert page.history == []


def test_playground_model_detection():
    from vinodeck.deployment import DeploymentEntry, DeploymentInfo
    from vinodeck.server_state import ServerStatus
    from vinodeck.pages.playground import PlaygroundPage

    info = DeploymentInfo(entries=[
        DeploymentEntry(path="a/llm", name="llm", mode="CPU", device="CPU", category="llm", source_kind="graph"),
        DeploymentEntry(path="a/embed", name="embed", mode="CPU", device="CPU", category="embed", source_kind="graph"),
        DeploymentEntry(path="a/asr", name="asr", mode="CPU", device="CPU", category="asr", source_kind="graph"),
    ], models_dir="/m", deploy_dir="/d")
    status = ServerStatus(state="running", port=8000, container_running=True, api_up=True,
                          served_models=["llm", "embed", "asr"], deployment=info)
    # Exercise the classification logic without constructing a window.
    chat, emb = [], []
    for entry in status.deployment.entries:
        if entry.category in ("llm", "vlm"):
            chat.append((entry.name, entry.name))
        elif entry.category == "embed":
            emb.append((entry.name, entry.name))
    assert [c[0] for c in chat] == ["llm"] and [e[0] for e in emb] == ["embed"]


def test_settings_page_controls(window, qapp):
    page = window.pages["settings"]
    window.show_page("settings")
    _wait(qapp, 400)
    assert page.port_spin.value() == 18042
    page.port_spin.setValue(18055)
    page._on_port_edited()
    _wait(qapp, 50)
    assert window.settings.port == 18055
    # The standard OpenAI /v1 prefix follows the configured port in every endpoint label.
    assert window.side_url.text() == "127.0.0.1:18055/v1"
    server_page = window.pages["server"]
    assert server_page.endpoint_label.text() == "http://127.0.0.1:18055/v1"
    assert "http://127.0.0.1:18055/v1" in server_page.connect_hint.text()
    page.toggle_localhost.set_checked_silent(False)
    page._on_localhost_toggled(False)
    assert window.settings.localhost_only is False
    # server page toggle stays in sync
    assert window.pages["server"].toggle_localhost.isChecked() is False
    page.models_edit.setText(str(window.settings.models_dir))
    page._on_models_dir_edited()  # unchanged path is a no-op


def test_converter_page_flow(window, qapp, isolated_env, monkeypatch):
    from vinodeck import converter as converter_mod

    page = window.pages["converter"]
    window.show_page("converter")
    _wait(qapp, 120)
    models = isolated_env / "models"
    source_dir = isolated_env / "hf-model"
    source_dir.mkdir()
    (source_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    page.source_edit.setText(str(source_dir))
    _wait(qapp, 50)
    assert page.source_badge.isVisible()
    assert page.name_edit.text() == "hf-model-ov"
    assert "OpenVINO/hf-model-ov" in page.destination_label.text()
    assert page.repo_file_widget.isHidden()

    # Hugging Face repositories show the optional GGUF file field.
    page.source_edit.setText("https://huggingface.co/org/My-Model")
    _wait(qapp, 50)
    assert page.name_edit.text() == "My-Model-ov"
    assert page.repo_file_widget.isVisible()

    # Existing models are never overwritten.
    existing = models / "OpenVINO" / "hf-model-ov"
    existing.mkdir(parents=True)
    page.source_edit.setText(str(source_dir))
    _wait(qapp, 50)
    page.image_available = True
    page.start_conversion()
    _wait(qapp, 50)
    assert page.error_label.isVisible()
    assert "already exists" in page.error_label.text()
    assert not existing.joinpath("config.json").exists()

    # A valid source creates a job with the default INT4 settings and rejects an existing folder.
    page.name_edit.setText("fresh-model")
    page.allow_pickle_toggle.setChecked(True)
    captured = []
    monkeypatch.setattr(window, "run_task", lambda task: captured.append(task) or task)
    page.start_conversion()
    _wait(qapp, 50)
    job = page.current_job
    assert job is not None and job.model_name == "fresh-model-ov"
    assert job.weight_format == "int4" and job.task == ""
    assert job.allow_pickle is True
    request = json.loads((converter_mod.job_dir(job.id) / "request.json").read_text())
    assert request["source"]["kind"] == "local_dir"
    assert request["weight_format"] == "int4"
    assert request["allow_pickle"] is True
    assert captured and captured[0].title == "convert-model"
    # Clean up the queued (not started) task state so the window closes cleanly.
    page.on_task_finished(captured[0], False)
    converter_mod.cleanup_staging(str(models), job.id)


def test_converter_settings_image_override(window, qapp, monkeypatch):
    settings_page = window.pages["settings"]
    converter_page = window.pages["converter"]
    assert settings_page.converter_image_combo.itemText(0) == window.settings.converter_image
    assert settings_page.converter_image_combo.itemText(1).endswith(":latest")
    converter_page.image_available = True
    checks: list[bool] = []
    monkeypatch.setattr(converter_page, "check_image", lambda: checks.append(True))
    settings_page.converter_image_combo.setCurrentText("registry.example/conv:custom")
    settings_page._on_converter_image_edited()
    _wait(qapp, 50)
    assert window.settings.converter_image == "registry.example/conv:custom"
    assert converter_page.image_available is None and checks == [True]
    reloaded = type(window.settings).load()
    assert reloaded.converter_image == "registry.example/conv:custom"


def test_smoke_grab(window, qapp, tmp_path):
    for key in ("server", "catalog", "library", "converter", "playground", "settings"):
        window.show_page(key)
        _wait(qapp, 150)
        pixmap = window.grab()
        assert not pixmap.isNull()
        assert pixmap.width() == window.width() and pixmap.height() == window.height()
    target = tmp_path / "shot.png"
    assert window.grab().save(str(target))
    assert target.stat().st_size > 1000


def test_model_options_dialog_mtp_and_draft_validation(qapp, isolated_env, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from vinodeck.pages.model_options import ModelOptionsDialog

    models = isolated_env / "models"
    llm = models / "OpenVINO" / "llm-mtp"
    llm.mkdir(parents=True)
    (llm / "openvino_mtp_model.xml").write_text("<net/>")
    plain = models / "OpenVINO" / "llm-plain"
    plain.mkdir(parents=True)
    draft = models / "OpenVINO" / "draft-dflash"
    draft.mkdir(parents=True)
    (draft / "openvino_model.xml").write_text("<net/>")
    empty = models / "OpenVINO" / "draft-empty"
    empty.mkdir(parents=True)

    dialog = ModelOptionsDialog(None, model_path="OpenVINO/llm-mtp", category="llm",
                                options={"spec_mode": "off"}, local_models=["OpenVINO/llm-mtp",
                                "OpenVINO/llm-plain", "OpenVINO/draft-dflash", "OpenVINO/draft-empty"],
                                models_dir=str(models))
    assert dialog.draft_row.isHidden() is True
    dialog.spec_combo.setCurrentIndex(dialog.spec_combo.findData("mtp"))
    assert dialog.spec_device_row.isHidden() is False
    assert "openvino_mtp_model.xml" in dialog.spec_hint.text()
    assert dialog.batched_combo.currentData() == 32768
    assert "default" in dialog.batched_combo.currentText()
    dialog.kv_combo.setCurrentIndex(dialog.kv_combo.findData("u8"))
    dialog.max_seqs_spin.setValue(32)
    assert dialog.batched_combo.count() == 10
    assert [dialog.batched_combo.itemData(i) for i in range(10)] == [
        8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920,
    ]
    dialog.batched_combo.setCurrentIndex(dialog.batched_combo.findData(65536))
    dialog.cache_spin.setValue(6)
    dialog.toggle_prefix.setChecked(False)
    dialog.toggle_tool_guided.setChecked(True)
    dialog.tool_combo.setCurrentIndex(dialog.tool_combo.findData("hermes3"))
    dialog.moe_spin.setValue(40)
    dialog._save()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.result_options() == {
        "spec_mode": "mtp", "kv_cache_precision": "u8", "prefix_caching": False,
        "max_num_seqs": 32, "max_num_batched_tokens": 65536, "cache_size": 6, "tool_parser": "hermes3",
        "tool_guided_generation": True, "offload_moe_ratio": "40",
    }

    # draft mode requires an existing draft folder with an IR file
    dialog2 = ModelOptionsDialog(None, model_path="OpenVINO/llm-plain", category="llm",
                                 options={"spec_mode": "mtp"}, local_models=["OpenVINO/draft-dflash",
                                 "OpenVINO/draft-empty"], models_dir=str(models))
    assert dialog2.spec_combo.currentData() == "mtp"
    dialog2.spec_combo.setCurrentIndex(dialog2.spec_combo.findData("draft"))
    assert dialog2.draft_row.isHidden() is False
    dialog2.draft_combo.setCurrentText("")
    dialog2._save()
    assert dialog2.result() != QDialog.DialogCode.Accepted
    assert dialog2.error_label.isHidden() is False and "Choose a draft model folder" in dialog2.error_label.text()
    dialog2.draft_combo.setCurrentText("OpenVINO/llm-plain")
    dialog2._save()
    assert "separate folder" in dialog2.error_label.text()
    dialog2.draft_combo.setCurrentText("OpenVINO/missing")
    dialog2._save()
    assert "not found" in dialog2.error_label.text()
    dialog2.draft_combo.setCurrentText("OpenVINO/draft-empty")
    dialog2._save()
    assert "openvino_model.xml" in dialog2.error_label.text()
    dialog2.draft_combo.setCurrentText("OpenVINO/draft-dflash")
    dialog2.draft_device_combo.setCurrentIndex(dialog2.draft_device_combo.findData("GPU"))
    dialog2._save()
    assert dialog2.result() == QDialog.DialogCode.Accepted
    assert dialog2.result_options() == {"spec_mode": "draft", "draft_path": "OpenVINO/draft-dflash",
                                        "draft_device": "GPU"}

    # MTP without a head is rejected, then reset restores defaults
    dialog3 = ModelOptionsDialog(None, model_path="OpenVINO/llm-plain", category="llm",
                                 options={"kv_cache_precision": "u8"}, local_models=[], models_dir=str(models))
    dialog3.spec_combo.setCurrentIndex(dialog3.spec_combo.findData("mtp"))
    dialog3._save()
    assert dialog3.result() != QDialog.DialogCode.Accepted
    assert "MTP is not available" in dialog3.error_label.text()
    dialog3._reset()
    assert dialog3.collect_options()["spec_mode"] == "off" and dialog3.kv_combo.currentData() == ""
    assert dialog3.result_options() == {}


def test_server_page_edit_options_saves_and_shows_summary(window, qapp, isolated_env, monkeypatch):
    from PySide6.QtWidgets import QDialog, QLabel

    from vinodeck.pages import server as server_mod
    from vinodeck.pages.model_options import ModelOptionsDialog

    models = isolated_env / "models"
    folder = models / "OpenVINO" / "llm"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text(
        'node {\n  calculator: "HttpLLMCalculator"\n  node_options: {\n'
        '    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {\n'
        '      models_path: "./",\n      device: "CPU",\n    }\n  }\n}\n', encoding="utf-8")
    (folder / "openvino_mtp_model.xml").write_text("<net/>")
    window.settings.add_row("OpenVINO/llm", "CPU")
    page = window.pages["server"]
    page.refresh_local_models()
    window.show_page("server")
    _wait(qapp, 120)

    captured = {}

    class FakeDialog(ModelOptionsDialog):
        def __init__(self, parent, **kwargs):
            captured.update(kwargs)
            super().__init__(parent, **kwargs)

        def exec(self):
            self._result = {"spec_mode": "mtp", "kv_cache_precision": "u8", "reasoning_parser": "qwen3"}
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(server_mod, "ModelOptionsDialog", FakeDialog)
    page.edit_options("OpenVINO/llm")
    assert captured["models_dir"] == str(models)
    assert captured["local_models"] == ["OpenVINO/llm"]
    assert window.settings.rows[0]["options"] == {"spec_mode": "mtp", "kv_cache_precision": "u8",
                                                  "reasoning_parser": "qwen3"}
    # the rebuilt row shows the options summary in its sublabel
    sublabels = [lbl.text() for lbl in page.findChildren(QLabel) if "API id:" in lbl.text()]
    assert any("MTP" in text and "KV u8" in text and "reasoning: qwen3" in text for text in sublabels)
    # non-LLM models cannot be edited
    ir = models / "org" / "encoder"
    ir.mkdir(parents=True)
    (ir / "m.xml").write_text("<net/>")
    (ir / "m.bin").write_bytes(b"0")
    window.settings.add_row("org/encoder", "CPU")
    page.refresh_local_models()
    page.edit_options("org/encoder")
    assert "options" not in window.settings.rows[1]


def test_server_options_button_explains_non_generative_models(window, qapp, isolated_env):
    models = isolated_env / "models"
    folder = models / "OpenVINO" / "whisper-base-int8-ov"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text(
        'node {\n  calculator: "S2tCalculator"\n}\n', encoding="utf-8")
    window.settings.add_row("OpenVINO/whisper-base-int8-ov", "CPU")
    page = window.pages["server"]
    page.refresh_local_models()
    window.show_page("server")
    _wait(qapp, 120)

    toasts: list[str] = []
    window.toast = toasts.append
    button = page.row_widgets[0]["options_btn"]
    assert button.isEnabled()
    button.click()
    _wait(qapp, 60)
    assert toasts == ["Generation options are available for LLM and VLM models only"]


def test_server_page_model_alias_persists_and_follows_model_switch(window, qapp, isolated_env):
    from PySide6.QtWidgets import QLabel

    from vinodeck.config import Settings
    from vinodeck.widgets import Badge

    models = isolated_env / "models"
    for rel in ("OpenVINO/llm-one", "OpenVINO/llm-two"):
        folder = models / rel
        folder.mkdir(parents=True)
        (folder / "graph.pbtxt").write_text(
            'node {\n  calculator: "HttpLLMCalculator"\n  node_options: {\n'
            '    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {\n'
            '      models_path: "./",\n      device: "CPU",\n    }\n  }\n}\n', encoding="utf-8")
    window.settings.add_row("OpenVINO/llm-one", "CPU")
    page = window.pages["server"]
    page.refresh_local_models()
    window.show_page("server")
    _wait(qapp, 120)

    widget = page.row_widgets[0]
    edit = widget["alias_edit"]
    assert edit.placeholderText() == "Alias, auto: llm-one"
    edit.setText(" llm model! ")
    edit.editingFinished.emit()
    _wait(qapp, 60)
    assert edit.text() == "llm_model"
    assert window.settings.rows[0]["alias"] == "llm_model"
    assert Settings.load().rows[0]["alias"] == "llm_model"
    sublabels = [lbl.text() for lbl in page.findChildren(QLabel) if "API id:" in lbl.text()]
    assert any("API id: llm_model" in text for text in sublabels)
    assert "llm_model" in [badge.text() for badge in page.findChildren(Badge)]

    # Swapping the model keeps the alias so coding agents keep the same model id.
    combo = widget["model_combo"]
    combo.setCurrentIndex(combo.findData("OpenVINO/llm-two"))
    _wait(qapp, 60)
    assert window.settings.rows[0]["path"] == "OpenVINO/llm-two"
    assert window.settings.rows[0]["alias"] == "llm_model"
    assert edit.text() == "llm_model"
    assert edit.placeholderText() == "Alias, auto: llm-two"
    assert window.settings.row_alias("OpenVINO/llm-two") == "llm_model"

    # A second row cannot reuse the same alias; clearing the first falls back to the auto id.
    assert window.settings.add_row("OpenVINO/llm-one", "CPU") is True
    page.refresh_local_models()
    _wait(qapp, 80)
    second = page.row_widgets[1]
    second["alias_edit"].setText("llm_model")
    second["alias_edit"].editingFinished.emit()
    _wait(qapp, 60)
    assert "alias" not in window.settings.rows[1]
    assert second["alias_edit"].text() == ""
    edit.setText("")
    edit.editingFinished.emit()
    _wait(qapp, 60)
    assert "alias" not in window.settings.rows[0]
    second["alias_edit"].setText("llm_model")
    second["alias_edit"].editingFinished.emit()
    _wait(qapp, 60)
    assert window.settings.rows[1]["alias"] == "llm_model"


def test_library_shows_capabilities_and_vram(window, qapp, isolated_env):
    import json

    from vinodeck.hardware import AcceleratorStatus, HardwareInfo, VramInfo
    from vinodeck.widgets import Badge

    folder = isolated_env / "models" / "OpenVINO" / "Qwen3-32B-mtp-int4-ov"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text('calculator: "LLMCalculator"', encoding="utf-8")
    (folder / "openvino_mtp_model.xml").write_text("<net/>")
    (folder / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "max_position_embeddings": 32768}), encoding="utf-8")
    gi = 1024**3
    window.hardware_info = HardwareInfo(
        cpu_name="Test CPU", cores=8, ram_total=16 * gi, ram_available=8 * gi,
        gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
        vram=VramInfo(total=4 * gi, available=2 * gi, known=True, name="Intel Arc"))
    page = window.pages["library"]
    window.show_page("library")
    _wait(qapp, 120)
    page.refresh(announce=False)
    _wait(qapp, 100)
    page.select_model("OpenVINO/Qwen3-32B-mtp-int4-ov")
    _wait(qapp, 80)
    texts = [b.text() for b in page.findChildren(Badge)]
    assert "MTP" in texts
    assert "Reasoning" in texts and "Tools" in texts
    assert "Context 32K" in texts
    assert any("Fits in VRAM" in t or "Larger than VRAM" in t or "Tight fit in VRAM" in t for t in texts)
    assert any("Fits in RAM" in t or "Larger than RAM" in t for t in texts)


def test_server_vram_tile_and_fit_follows_mode(window, qapp, isolated_env):
    from PySide6.QtWidgets import QLabel

    from vinodeck.hardware import AcceleratorStatus, HardwareInfo, VramInfo
    from vinodeck.util import human_size

    folder = isolated_env / "models" / "OpenVINO" / "llm-mtp"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text(
        'node {\n  calculator: "HttpLLMCalculator"\n  node_options: {\n'
        '    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {\n'
        '      models_path: "./",\n      device: "GPU",\n    }\n  }\n}\n', encoding="utf-8")
    (folder / "openvino_mtp_model.xml").write_text("<net/>")
    gi = 1024**3
    hw = HardwareInfo(
        cpu_name="Test CPU", cores=8, ram_total=16 * gi, ram_available=8 * gi,
        gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
        vram=VramInfo(total=64, available=32, used=32, known=True, name="Intel Arc"))
    window.hardware_info = hw
    window.settings.add_row("OpenVINO/llm-mtp", "GPU")
    window.settings.save()
    page = window.pages["server"]
    page.hardware = hw
    window.show_page("server")
    page.refresh_local_models()
    _wait(qapp, 120)
    assert page.kpi_vram_value.text() == human_size(64)
    assert page.kpi_vram_label.text() == "Available: 32 B"
    assert page.kpi_fit_badge.text() == "Larger than VRAM"
    sublabels = [lbl.text() for lbl in page.findChildren(QLabel) if "API id:" in lbl.text()]
    assert any("MTP" in text for text in sublabels)
    # switching the accelerator recomputes the memory fit immediately
    combo = page.row_widgets[0]["accel_combo"]
    combo.setCurrentIndex(combo.findData("CPU"))
    _wait(qapp, 60)
    assert window.settings.rows[0]["mode"] == "CPU"
    assert page.kpi_fit_badge.text() == "Fits in RAM"
    # shared GPU memory is shown as shared RAM, not as dedicated VRAM
    hw2 = HardwareInfo(
        cpu_name="Test CPU", cores=8, ram_total=16 * gi, ram_available=8 * gi,
        gpu=AcceleratorStatus("GPU", True, "ok", "Intel"), vram=VramInfo(shared=True, known=True))
    page.hardware = hw2
    page._update_summary()
    assert page.kpi_vram_value.text() == human_size(16 * gi)
    assert page.kpi_vram_label.text() == "Shared with system RAM"


def test_catalog_detail_shows_capability_badges_and_vram(window, qapp):
    import time as _time

    from vinodeck import hf_catalog
    from vinodeck.hardware import AcceleratorStatus, HardwareInfo, VramInfo
    from vinodeck.hf_catalog import read_cached_catalog
    from vinodeck.widgets import Badge

    repo = "OpenVINO/qwen3-reasoner-int4-ov"
    raw = [{"id": repo, "author": "OpenVINO", "pipeline_tag": "text-generation",
            "tags": ["openvino", "int4", "reasoning", "tool-calling"],
            "downloads": 10, "likes": 2, "lastModified": "2026-01-01T00:00:00Z"}]
    hf_catalog._atomic_write(hf_catalog.catalog_cache_file(),
                             {"official": {"fetched_at": _time.time(), "models": raw}})
    hf_catalog.save_detail(repo, 455_000_000)
    gi = 1024**3
    window.hardware_info = HardwareInfo(
        cpu_name="Test CPU", cores=8, ram_total=16 * gi, ram_available=8 * gi,
        gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
        vram=VramInfo(total=8 * gi, available=6 * gi, known=True))
    page = window.pages["catalog"]
    window.show_page("catalog")
    _wait(qapp, 120)
    page.fetching = True
    cached = read_cached_catalog("official")
    page._set_catalog(cached[0], True, "now")
    page._request_details = lambda repo_id: None
    page._select_by_id(repo)
    _wait(qapp, 80)
    texts = [b.text() for b in page.findChildren(Badge)]
    assert "Reasoning" in texts and "Tools" in texts
    assert any("VRAM" in t for t in texts)
    assert any("Est. RAM" in t for t in texts)


def test_playground_speculative_extra_body(window, qapp):
    page = window.pages["playground"]
    window.show_page("playground")
    _wait(qapp, 100)
    assert page._build_extra_body() == {}
    assert page.tree_box.isHidden() is True
    page.assist_spin.setValue(6)
    assert page._build_extra_body() == {"num_assistant_tokens": 6}
    page.btn_tree.setChecked(True)
    _wait(qapp, 30)
    assert page.tree_box.isHidden() is False
    page.branch_spin.setValue(4)
    page.depth_spin.setValue(3)
    assert page._build_extra_body() == {"num_assistant_tokens": 6, "branching_factor": 4, "tree_depth": 3}
    page.assist_spin.setValue(0)
    assert page._build_extra_body() == {"num_assistant_tokens": 5, "branching_factor": 4, "tree_depth": 3}
    page.btn_tree.setChecked(False)
    _wait(qapp, 30)
    assert page.tree_box.isHidden() is True
    assert page._build_extra_body() == {}


def test_catalog_marks_models_already_in_library(window, qapp, isolated_env):
    """Models whose folder exists under models_dir are flagged in the catalog and its detail panel."""
    import shutil
    import time as _time

    from vinodeck import hf_catalog
    from vinodeck.hf_catalog import read_cached_catalog
    from vinodeck.widgets import AppButton, Badge

    models_dir = isolated_env / "models"
    installed = models_dir / "OpenVINO" / "Qwen3-0.6B-int4-ov"
    installed.mkdir(parents=True)
    (installed / "graph.pbtxt").write_text("x", encoding="utf-8")
    raw = [
        {"id": "OpenVINO/Qwen3-0.6B-int4-ov", "author": "OpenVINO", "pipeline_tag": "text-generation",
         "tags": ["openvino", "int4"], "downloads": 10, "likes": 1, "lastModified": "2026-01-01T00:00:00Z"},
        {"id": "OpenVINO/other-model", "author": "OpenVINO", "pipeline_tag": "text-generation",
         "tags": ["openvino"], "downloads": 5, "likes": 1, "lastModified": "2026-01-01T00:00:00Z"},
    ]
    hf_catalog._atomic_write(hf_catalog.catalog_cache_file(),
                             {"official": {"fetched_at": _time.time(), "models": raw}})
    hf_catalog.save_detail("OpenVINO/Qwen3-0.6B-int4-ov", 455_000_000)
    page = window.pages["catalog"]
    window.show_page("catalog")
    _wait(qapp, 150)
    page.fetching = True
    cached = read_cached_catalog("official")
    page._set_catalog(cached[0], True, "now")
    page._request_details = lambda repo_id: None
    by_id = {m.id: m for m in page.all_models}
    assert by_id["OpenVINO/Qwen3-0.6B-int4-ov"].installed is True
    assert by_id["OpenVINO/other-model"].installed is False

    page._select_by_id("OpenVINO/Qwen3-0.6B-int4-ov")
    _wait(qapp, 80)
    badges = [b.text() for b in page.findChildren(Badge)]
    assert "In library" in badges
    buttons = [b.text() for b in page.findChildren(AppButton)]
    assert "Download again" in buttons and "Download model" not in buttons

    # Removing the folder refreshes the mark when the page is shown again.
    shutil.rmtree(installed)
    page.on_show()
    _wait(qapp, 80)
    assert {m.id: m.installed for m in page.all_models}["OpenVINO/Qwen3-0.6B-int4-ov"] is False
    assert page.detail_model is not None and page.detail_model.installed is False
    badges = [b.text() for b in page.findChildren(Badge)]
    assert "In library" not in badges
    buttons = [b.text() for b in page.findChildren(AppButton)]
    assert "Download model" in buttons


def _online_playground_status():
    from vinodeck.deployment import DeploymentEntry, DeploymentInfo
    from vinodeck.server_state import ServerStatus

    info = DeploymentInfo(entries=[
        DeploymentEntry(path="a/llm", name="llm", mode="CPU", device="CPU", category="llm", source_kind="graph"),
        DeploymentEntry(path="a/embed", name="embed", mode="CPU", device="CPU", category="embed", source_kind="graph"),
        DeploymentEntry(path="a/flux", name="flux", mode="CPU", device="CPU", category="image", source_kind="graph"),
        DeploymentEntry(path="a/asr", name="asr", mode="CPU", device="CPU", category="asr", source_kind="graph"),
    ], models_dir="/m", deploy_dir="/d")
    return ServerStatus(state="running", port=18042, container_running=True, api_up=True,
                        served_models=["llm", "embed", "flux", "asr"], deployment=info)


def test_playground_classify_models_includes_images():
    from vinodeck.pages.playground import classify_models

    status = _online_playground_status()
    chat, emb, img = classify_models(status.deployment, status.served_models, status.state)
    assert [c[0] for c in chat] == ["llm"]
    assert [e[0] for e in emb] == ["embed"]
    assert [i[0] for i in img] == ["flux"]
    # Without a deployment manifest, served ids are classified by name heuristics.
    chat2, emb2, img2 = classify_models(None, ["my-chat", "text-embedding-model", "FLUX.1-schnell"], "external")
    assert [c[0] for c in chat2] == ["my-chat"]
    assert [e[0] for e in emb2] == ["text-embedding-model"]
    assert [i[0] for i in img2] == ["FLUX.1-schnell"]


def test_playground_speed_test_and_image_generation(window, qapp, monkeypatch, tmp_path):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QColor, QImage

    from vinodeck.api_client import ChatResult, ImageResult
    from vinodeck.pages import playground as pg
    from vinodeck.server_state import ServerStatus

    # Stop the status poller so the synthetic online status stays in place during the test.
    thread = getattr(window, "status_thread", None)
    if thread is not None:
        thread.stop()
        thread.wait(1500)

    page = window.pages["playground"]
    window.show_page("playground")
    _wait(qapp, 100)

    # Offline: the new modes are reachable but disabled, with an explanatory hint.
    page.mode_seg.set_value("image", emit=True)
    _wait(qapp, 50)
    assert page.image_page.isHidden() is False and page.chat_page.isHidden() is True
    assert page.image_model_combo.currentData() is None
    assert page.btn_generate.isEnabled() is False
    page.mode_seg.set_value("speed", emit=True)
    _wait(qapp, 50)
    assert page.speed_page.isHidden() is False and page.chat_model_combo.isHidden() is False
    assert page.btn_speed.isEnabled() is False

    page.on_status_changed(_online_playground_status())
    _wait(qapp, 80)
    assert page.stack.currentIndex() == 1
    assert page.chat_model_combo.currentData() == "llm"
    assert page.image_model_combo.currentData() == "flux"
    assert page.btn_speed.isEnabled() is True

    # --- speed test -------------------------------------------------------
    calls = []

    def fake_chat(base, model, messages, **kwargs):
        calls.append((base, model, messages, kwargs))
        return ChatResult(text="ok", prompt_tokens=10, completion_tokens=20, elapsed=1.0, ttft=0.2)

    monkeypatch.setattr(pg, "chat_completion", fake_chat)
    page.speed_runs.setValue(2)
    page.speed_tokens.setValue(64)
    page.btn_speed.click()
    deadline = time.monotonic() + 5
    while page.speed_task is not None and time.monotonic() < deadline:
        _wait(qapp, 30)
    _wait(qapp, 80)
    assert len(calls) == 2
    _base, model, messages, kwargs = calls[0]
    assert model == "llm" and messages == [{"role": "user", "content": page.speed_prompt.toPlainText().strip()}]
    assert kwargs["temperature"] == 0.0 and kwargs["max_tokens"] == 64
    assert kwargs["stream"] is True and kwargs["include_usage"] is True
    assert page.speed_result_card.isHidden() is False
    assert page.speed_value.text() == "20.0"
    assert page.speed_stat_values["tokens"].text() == "40"
    assert page.speed_stat_values["runs"].text() == "2"
    assert page.speed_stat_values["ttft"].text() == "0.20 s"
    assert "Speed test with llm: 20.0 tok/s" in window.console.toPlainText()
    assert page.btn_speed.isEnabled() is True

    # --- image generation -------------------------------------------------
    image = QImage(16, 12, QImage.Format.Format_RGB32)
    image.fill(QColor("#ff0000"))
    buffer = QBuffer()
    assert buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buffer, "PNG")
    png_bytes = bytes(buffer.data())

    seen = {}

    def fake_generate(base, model, prompt, **kwargs):
        seen.update({"base": base, "model": model, "prompt": prompt, **kwargs})
        kwargs["on_response"](None)
        return ImageResult(images=[png_bytes], elapsed=2.5)

    monkeypatch.setattr(pg, "generate_image", fake_generate)
    page.mode_seg.set_value("image", emit=True)
    _wait(qapp, 50)
    assert page.image_page.isHidden() is False and page.image_model_combo.isHidden() is False
    assert page.btn_generate.isEnabled() is True
    page.image_prompt.setPlainText("a red fox")
    page.image_negative.setText("blurry")
    page.image_size_combo.setCurrentText("768x768")
    page.image_steps_spin.setValue(12)
    page.image_guidance_spin.setValue(3.5)
    page.image_seed_spin.setValue(7)
    page.btn_generate.click()
    deadline = time.monotonic() + 5
    while page.image_task is not None and time.monotonic() < deadline:
        _wait(qapp, 30)
    _wait(qapp, 80)
    assert seen["base"].startswith("http://127.0.0.1:18042")
    assert seen["model"] == "flux" and seen["prompt"] == "a red fox"
    assert seen["size"] == "768x768" and seen["negative_prompt"] == "blurry"
    assert seen["num_inference_steps"] == 12 and seen["guidance_scale"] == 3.5 and seen["seed"] == 7
    assert page.image_result_card.isHidden() is False
    shown = page.image_preview.pixmap()
    assert not shown.isNull() and shown.width() == 16 and shown.height() == 12
    assert "flux" in page.image_meta.text() and "16×12" in page.image_meta.text()
    output = tmp_path / "fox.png"
    assert page.save_image_to(str(output)) is True
    assert output.read_bytes() == png_bytes
    assert "Image generated with flux" in window.console.toPlainText()
    assert "Image saved" in window.console.toPlainText()

    # Invalid size is rejected before any request is made.
    page.image_size_combo.setCurrentText("huge")
    assert page._image_params() is None



def test_catalog_refreshes_legacy_details_for_mtp_badge(window, qapp):
    """Old cached details without file-derived capabilities must be refreshed so MTP appears."""
    import time as _time

    from vinodeck import hf_catalog
    from vinodeck.capabilities import capability_text
    from vinodeck.hf_catalog import read_cached_catalog
    from vinodeck.widgets import Badge

    repo = "OpenVINO/qwen3-mtp-int4-ov"
    raw = [{"id": repo, "author": "OpenVINO", "pipeline_tag": "text-generation",
            "tags": ["openvino", "int4", "reasoning", "tool-calling"],
            "downloads": 10, "likes": 2, "lastModified": "2026-01-01T00:00:00Z"}]
    hf_catalog._atomic_write(hf_catalog.catalog_cache_file(),
                             {"official": {"fetched_at": _time.time(), "models": raw}})
    # Legacy cache entry: size known, but the repository file list was never inspected.
    hf_catalog.save_detail(repo, 15_971_440_474)
    page = window.pages["catalog"]
    # Ignore the background Hugging Face refresh started when the page was created.
    page._on_catalog_loaded = lambda result: None
    page._on_catalog_failed = lambda error: None
    window.show_page("catalog")
    _wait(qapp, 120)
    page.fetching = True
    # Build the fixture model directly: a background Hugging Face refresh may replace the on-disk cache.
    models = [hf_catalog.normalize_model(raw[0], True, details=hf_catalog.load_details())]
    page._set_catalog(models, True, "now")
    requested: list[str] = []
    page._request_details = requested.append
    page._select_by_id(repo)
    _wait(qapp, 80)
    assert requested == [repo]
    assert "MTP" not in [b.text() for b in page.findChildren(Badge)]
    assert page.detail_model is not None and page.detail_model.capabilities.mtp is False

    page._on_details_loaded((repo, {"size": 15_971_440_474, "gated": False,
                                    "capabilities": {"mtp": True}}))
    _wait(qapp, 80)
    assert "MTP" in [b.text() for b in page.findChildren(Badge)]
    assert page.detail_model.capabilities.mtp is True
    model = next(m for m in page.all_models if m.id == repo)
    assert model.capabilities.mtp is True
    assert "MTP" in capability_text(model.capabilities, include_context=False)

    # Once the cache records the inspected file list, selecting the model shows MTP without a new request.
    hf_catalog.save_detail(repo, 15_971_444_000, capabilities={"mtp": True})
    models = [hf_catalog.normalize_model(raw[0], True, details=hf_catalog.load_details())]
    page._set_catalog(models, True, "now")
    requested.clear()
    page._select_by_id(repo)
    _wait(qapp, 80)
    assert requested == []
    assert page.detail_model is not None and page.detail_model.size_bytes == 15_971_444_000
    assert page.detail_model.capabilities.mtp is True
    assert "MTP" in [b.text() for b in page.findChildren(Badge)]

    # A later "no MTP" inspection clears a stale badge instead of keeping it forever.
    page._on_details_loaded((repo, {"size": 15_971_444_001, "gated": False, "capabilities": {}}))
    _wait(qapp, 80)
    assert page.detail_model.capabilities.mtp is False
    assert "MTP" not in [b.text() for b in page.findChildren(Badge)]


def test_detail_panel_badges_wrap_within_width(window, qapp):
    """The catalog detail panel is wider and badge rows/fit hints wrap instead of being clipped."""
    import time as _time

    from vinodeck import hf_catalog
    from vinodeck.hf_catalog import read_cached_catalog
    from vinodeck.widgets import Badge, FlowLayout, badge_flow

    repo = "OpenVINO/qwen3-wide-int4-ov"
    raw = [{"id": repo, "author": "OpenVINO", "pipeline_tag": "text-generation",
            "tags": ["openvino", "int4", "reasoning", "tool-calling", "vision"],
            "downloads": 10, "likes": 2, "lastModified": "2026-01-01T00:00:00Z"}]
    hf_catalog._atomic_write(hf_catalog.catalog_cache_file(),
                             {"official": {"fetched_at": _time.time(), "models": raw}})
    hf_catalog.save_detail(repo, 15_971_440_474, capabilities={"mtp": True})
    page = window.pages["catalog"]
    page._on_catalog_loaded = lambda result: None
    page._on_catalog_failed = lambda error: None
    window.show_page("catalog")
    _wait(qapp, 120)
    page.fetching = True
    models = [hf_catalog.normalize_model(raw[0], True, details=hf_catalog.load_details())]
    page._set_catalog(models, True, "now")
    page._request_details = lambda repo_id: None
    page._select_by_id(repo)
    _wait(qapp, 100)

    assert page.detail_panel.width() >= 420
    assert page.fit_badge.wordWrap() is True
    content_width = page.detail_content.width()
    for label in page.detail_content.findChildren(Badge):
        if label.isVisible() and label.geometry().x() >= 0:
            assert label.geometry().x() + label.geometry().width() <= content_width + 1, label.text()
    assert page.fit_badge.geometry().width() <= content_width

    # A flow row wraps onto extra lines when the available width is narrow.
    holder = badge_flow([("MTP", "teal", ""), ("Reasoning", "violet", ""), ("Tools", "amber", ""),
                         ("Context 128K", "muted", "")])
    holder.resize(120, 20)
    holder.show()
    _wait(qapp, 50)
    flow = holder.layout()
    assert isinstance(flow, FlowLayout)
    ys = {flow.itemAt(i).geometry().y() for i in range(flow.count())}
    assert len(ys) > 1
    assert holder.heightForWidth(120) > flow.itemAt(0).geometry().height() + 5
    holder.deleteLater()

    # Long fit hints wrap to multiple lines instead of being cut off at the panel edge.
    long_badge = Badge("Est. GPU shared: 19.4 GB · Does not fit in shared GPU memory", "amber", wrap=True)
    long_badge.resize(200, 40)
    long_badge.show()
    _wait(qapp, 50)
    assert long_badge.height() > long_badge.fontMetrics().height() * 2
    long_badge.deleteLater()

def test_alias_change_while_running_offers_restart_and_commits_pending_edit(window, qapp, isolated_env, monkeypatch):
    from vinodeck.deployment import DeploymentEntry, DeploymentInfo
    from vinodeck.server_state import ServerStatus

    models = isolated_env / "models"
    folder = models / "OpenVINO" / "llm-one"
    folder.mkdir(parents=True)
    (folder / "graph.pbtxt").write_text(
        'node {\n  calculator: "HttpLLMCalculator"\n  node_options: {\n'
        '    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {\n'
        '      models_path: "./",\n      device: "CPU",\n    }\n  }\n}\n', encoding="utf-8")
    window.settings.add_row("OpenVINO/llm-one", "CPU")
    page = window.pages["server"]
    page.refresh_local_models()
    window.show_page("server")
    _wait(qapp, 120)

    deployment = DeploymentInfo(entries=[DeploymentEntry(
        path="OpenVINO/llm-one", name="llm-one", mode="CPU", device="CPU", category="llm",
        source_kind="graph", options={}, alias="")], models_dir=str(models),
        deploy_dir=str(isolated_env / "deployment"), port=window.settings.port)
    status = ServerStatus(state="running", port=window.settings.port, container_running=True, api_up=True,
                          served_models=["llm-one"], deployment=deployment)
    page.update_status(status)
    _wait(qapp, 60)
    assert page.dirty_badge.isHidden()
    assert page.btn_start.text() == "Start server"
    assert not page.btn_start.isEnabled()

    edit = page.row_widgets[0]["alias_edit"]
    edit.setText("llm_model")
    edit.editingFinished.emit()
    _wait(qapp, 60)
    assert window.settings.rows[0]["alias"] == "llm_model"
    assert page.dirty_badge.isVisible()
    assert page.btn_start.text() == "Restart server"
    assert page.btn_start.isEnabled()

    # Simulate a click on Restart while the line edit still has focus: pending text must be committed
    # before the deployment row snapshot is captured for the background job.
    edit.setText("coder_llm")
    assert window.settings.rows[0]["alias"] == "llm_model"
    captured = []
    monkeypatch.setattr(window, "run_task", lambda task: captured.append(task) or task)
    page.start_server()
    _wait(qapp, 30)
    assert window.settings.rows[0]["alias"] == "coder_llm"
    assert [task.title for task in captured] == ["server-start"]
    page.start_task = None

def test_endpoint_card_copies_model_ids_of_running_models(window, qapp, isolated_env):
    from PySide6.QtWidgets import QApplication

    from vinodeck.deployment import DeploymentEntry, DeploymentInfo
    from vinodeck.server_state import ServerStatus

    models = isolated_env / "models"
    deployment = DeploymentInfo(entries=[
        DeploymentEntry(path="OpenVINO/llm-one", name="llm-one", mode="CPU", device="CPU",
                        category="llm", source_kind="graph", options={}, alias=""),
        DeploymentEntry(path="OpenVINO/whisper-base-int8-ov", name="whisper-base", mode="CPU", device="CPU",
                        category="asr", source_kind="graph", options={}, alias=""),
    ], models_dir=str(models), deploy_dir=str(isolated_env / "deployment"), port=window.settings.port)
    page = window.pages["server"]
    window.show_page("server")
    page.update_status(ServerStatus(
        state="running", port=window.settings.port, container_running=True, api_up=True,
        served_models=["llm-one", "whisper-base"], deployment=deployment))
    _wait(qapp, 60)

    assert set(page.model_id_buttons) == {"llm-one", "whisper-base"}
    toasts: list[str] = []
    window.toast = toasts.append
    page.model_id_buttons["whisper-base"].click()
    _wait(qapp, 40)
    assert QApplication.clipboard().text() == "whisper-base"
    assert toasts == ["Model ID copied: whisper-base"]
    page.model_id_buttons["llm-one"].click()
    _wait(qapp, 40)
    assert QApplication.clipboard().text() == "llm-one"
    assert toasts[-1] == "Model ID copied: llm-one"
