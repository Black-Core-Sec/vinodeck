"""Locate bundled resources both from a source checkout and from a PyInstaller build."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def app_base_dir() -> Path:
    """Root that contains `assets/` and the package (works in source and in an AppImage)."""
    bundled = getattr(sys, "_MEIPASS", None)
    if bundled:
        return Path(bundled)
    return Path(__file__).resolve().parents[2]


def asset_path(*parts: str) -> Path:
    return app_base_dir().joinpath("assets", *parts)


def find_asset(*parts: str) -> Path | None:
    direct = asset_path(*parts)
    if direct.exists():
        return direct
    # PyInstaller one-file builds add data next to the executable's internal folder.
    executable_dir = Path(os.path.dirname(os.path.abspath(sys.executable)))
    for candidate in (executable_dir / "assets", executable_dir / "_internal" / "assets"):
        full = candidate.joinpath(*parts)
        if full.exists():
            return full
    return None
