"""Translation catalog tests: every tr("...") literal must have a Russian translation."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from vinodeck import i18n
from vinodeck.i18n import resolve_language, set_language, system_language, tr

SRC = Path(__file__).resolve().parents[1] / "src" / "vinodeck"
RU = json.loads((SRC / "locale" / "ru.json").read_text(encoding="utf-8"))


def _literal_tr_strings() -> set[str]:
    strings: set[str] = set()
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    strings.add(arg.value)
    return strings


def test_catalog_is_valid_json_object():
    assert isinstance(RU, dict) and len(RU) > 400
    assert all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in RU.items())


def test_every_literal_tr_string_is_translated():
    missing = sorted(s for s in _literal_tr_strings() if s not in RU)
    assert missing == [], f"untranslated strings: {missing}"


def test_format_placeholders_match():
    pattern = re.compile(r"\{[^{}]*\}")
    for key, value in RU.items():
        assert sorted(pattern.findall(key)) == sorted(pattern.findall(value)), f"placeholder mismatch: {key!r}"


def test_russian_catalog_has_no_english_leftovers_for_common_labels():
    for key in ("Settings", "Server", "Model catalog", "Local library", "Playground", "Start server", "Stop"):
        assert RU[key] != key, f"{key!r} should differ from English"
        assert re.search(r"[А-Яа-яЁё]", RU[key]), f"{key!r} has no Cyrillic"


def test_language_switch():
    assert set_language("en") == "en"
    assert tr("Settings") == "Settings"
    assert tr("unknown string stays") == "unknown string stays"
    assert set_language("ru") == "ru"
    assert i18n.language() == "ru"
    assert tr("Settings") == RU["Settings"]
    assert tr("Playground") == "Песочница"
    # formatting works through translations
    assert "порту 8000" in tr("Another OVMS instance is answering on port {port}.").format(port=8000)
    set_language("en")


def test_resolve_language_preference():
    assert resolve_language("ru") == "ru"
    assert resolve_language("en") == "en"
    assert resolve_language("system") == system_language()
    assert resolve_language("") == system_language()
    assert resolve_language("de") == system_language()


def test_system_language_from_env(monkeypatch):
    monkeypatch.setenv("LC_ALL", "ru_RU.UTF-8")
    monkeypatch.setenv("LANG", "ru_RU.UTF-8")
    assert system_language() == "ru"
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    monkeypatch.setenv("LANG", "de_DE.UTF-8")
    monkeypatch.setenv("LC_MESSAGES", "de_DE.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de")
    monkeypatch.setattr("locale.getlocale", lambda: (None, None))
    assert system_language() == "en"
