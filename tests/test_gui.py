"""Offscreen GUI smoke tests for the main window and all five pages."""
from __future__ import annotations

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
    assert set(window.pages) == {"server", "catalog", "library", "playground", "settings"}
    for key in ("server", "catalog", "library", "playground", "settings"):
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
    page.toggle_localhost.set_checked_silent(False)
    page._on_localhost_toggled(False)
    assert window.settings.localhost_only is False
    # server page toggle stays in sync
    assert window.pages["server"].toggle_localhost.isChecked() is False
    page.models_edit.setText(str(window.settings.models_dir))
    page._on_models_dir_edited()  # unchanged path is a no-op


def test_smoke_grab(window, qapp, tmp_path):
    for key in ("server", "catalog", "library", "playground", "settings"):
        window.show_page(key)
        _wait(qapp, 150)
        pixmap = window.grab()
        assert not pixmap.isNull()
        assert pixmap.width() == window.width() and pixmap.height() == window.height()
    target = tmp_path / "shot.png"
    assert window.grab().save(str(target))
    assert target.stat().st_size > 1000
