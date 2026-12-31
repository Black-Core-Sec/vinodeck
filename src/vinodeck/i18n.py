"""Tiny translation layer.

User-visible strings are written in English in the source and translated with
``tr("...")``. Catalogs live in ``locale/<lang>.json`` next to this module.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SUPPORTED = ("ru", "en")
_LANG = "en"
_CATALOG: dict[str, str] = {}


def _locale_dir() -> Path:
    bundled = getattr(sys, "_MEIPASS", None)
    candidates: list[Path] = []
    if bundled:
        base = Path(bundled)
        candidates += [base / "vinodeck" / "locale", base / "locale"]
    local = Path(__file__).resolve().parent / "locale"
    candidates.append(local)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return local


def system_language() -> str:
    """Best-effort UI language from the environment (ru or en)."""
    for variable in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        value = os.environ.get(variable, "").strip()
        if value:
            code = value.split(":")[0].split(".")[0].split("_")[0].lower()
            if code in SUPPORTED:
                return code
    try:
        import locale as _locale

        code = (_locale.getlocale()[0] or "").split("_")[0].lower()
        if code in SUPPORTED:
            return code
    except Exception:
        pass
    return "en"


def resolve_language(preference: str = "") -> str:
    """Turn a stored preference ('', 'system', 'ru', 'en') into a language code."""
    pref = (preference or "").strip().lower()
    if pref in SUPPORTED:
        return pref
    return system_language()


def set_language(preference: str = "") -> str:
    """Activate a language and return the resulting code."""
    global _LANG, _CATALOG
    lang = resolve_language(preference)
    catalog: dict[str, str] = {}
    if lang != "en":
        path = _locale_dir() / f"{lang}.json"
        try:
            catalog = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            catalog = {}
    _LANG, _CATALOG = lang, catalog
    return lang


def language() -> str:
    return _LANG


def tr(text: str) -> str:
    """Translate an English source string; unknown strings are returned unchanged."""
    return _CATALOG.get(text, text)
