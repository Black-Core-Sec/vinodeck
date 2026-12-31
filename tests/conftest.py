"""Shared test fixtures: every test gets private XDG folders and an offscreen Qt platform."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Point settings, cache and deployment folders at a throw-away directory."""
    for key, sub in (("VINODECK_CONFIG_DIR", "config"), ("VINODECK_CACHE_DIR", "cache"),
                     ("VINODECK_DATA_DIR", "data")):
        target = tmp_path / sub
        target.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(key, str(target))
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setenv("VINODECK_MODELS_DIR", str(models))
    from vinodeck.i18n import set_language

    set_language("en")
    yield tmp_path


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    return app
