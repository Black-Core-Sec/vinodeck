"""Small formatting and filesystem helpers shared by UI and backend code."""
from __future__ import annotations

import os
import re
import shlex
import socket
from datetime import datetime, timezone
from pathlib import Path

from .i18n import tr


def human_size(num: float | int | None) -> str:
    """Format a byte count using binary units (1.4 GB, 642 MB, 512 KB)."""
    if num is None:
        return "—"
    total = float(num)
    if total < 1024:
        return f"{int(total)} B"
    for unit, factor in (("KB", 1024.0), ("MB", 1024.0**2), ("GB", 1024.0**3), ("TB", 1024.0**4)):
        scaled = total / factor
        if scaled < 1024 or unit == "TB":
            if scaled >= 100:
                number = f"{scaled:.0f}"
            elif scaled >= 10:
                number = f"{scaled:.1f}".rstrip("0").rstrip(".")
            else:
                number = f"{scaled:.2f}".rstrip("0").rstrip(".")
            unit_label = tr(unit)
            return f"{number} {unit_label}"
    return "—"


def human_count(num: int | None) -> str:
    """Compact download/like counts: 77100 -> 77.1k, 1200000 -> 1.2M."""
    if num is None:
        return "—"
    n = float(num)
    for suffix in ("", "k", "M", "B"):
        if abs(n) < 1000 or suffix == "B":
            if suffix == "":
                return str(int(n))
            return f"{n:.1f}".rstrip("0").rstrip(".") + suffix
        n /= 1000.0
    return str(num)


def relative_time(iso_date: str | None) -> str:
    """'2026-10-16T08:04:34.000Z' -> '2 months ago'."""
    if not iso_date:
        return "—"
    try:
        then = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
    except ValueError:
        return "—"
    seconds = max(0, int((datetime.now(timezone.utc) - then).total_seconds()))
    if seconds < 60:
        return tr("just now")
    if seconds < 3600:
        return tr("{n} min ago").format(n=seconds // 60)
    if seconds < 86400:
        return tr("{n} h ago").format(n=seconds // 3600)
    days = seconds // 86400
    if days < 30:
        return tr("{n} d ago").format(n=days)
    months = days // 30
    if months < 12:
        return tr("{n} mo ago").format(n=months)
    years = days // 365
    return tr("{n} y ago").format(n=years)


def home_abbrev(path: str | os.PathLike) -> str:
    """Replace the home prefix with ~ for display."""
    text = os.path.abspath(os.path.expanduser(str(path)))
    home = os.path.expanduser("~")
    if text == home:
        return "~"
    if text.startswith(home + os.sep):
        return "~" + text[len(home):]
    return text


def safe_slug(text: str, fallback: str = "model") -> str:
    """Make a string usable as an OVMS model id / container suffix."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.")
    return cleaned or fallback


def shorten(text: str, limit: int = 80) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def command_preview(cmd: list[str] | tuple[str, ...]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def parse_version(text: str) -> tuple[int, ...]:
    """Extract a leading numeric version tuple from a string like '29.1.2, build ...'."""
    match = re.search(r"(\d+(?:\.\d+){1,3})", text or "")
    if not match:
        return ()
    try:
        return tuple(int(part) for part in match.group(1).split("."))
    except ValueError:
        return ()


def port_is_open(host: str, port: int, timeout: float = 0.25) -> bool:
    """True when something is accepting TCP connections at host:port."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 60:
        return tr("{n} s").format(n=seconds)
    minutes, secs = divmod(seconds, 60)
    return tr("{m} min {s} s").format(m=minutes, s=secs)
