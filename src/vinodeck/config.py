"""Persistent application settings and XDG paths."""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import APP_ID, __version__
from .model_options import compact_model_options, normalize_model_options
from .models import sanitize_alias

DEFAULT_IMAGE = "openvino/model_server:latest-gpu"
CONVERTER_IMAGE_REPOSITORY = "ghcr.io/black-core-sec/vinodeck-converter"
DEFAULT_CONVERTER_IMAGE = f"{CONVERTER_IMAGE_REPOSITORY}:{__version__}"
_CONVERTER_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


def is_official_converter_image(value: str) -> bool:
    """True for an official converter image pinned to a numeric VinoDeck version tag."""
    prefix = CONVERTER_IMAGE_REPOSITORY + ":"
    return value.startswith(prefix) and bool(_CONVERTER_VERSION_RE.match(value[len(prefix):]))
DEFAULT_PORT = 8000
API_PREFIX = "/v1"  # OpenAI-compatible API prefix exposed by OVMS (also accepts /v3)
CONTAINER_NAME = "vinodeck-server"
PULL_CONTAINER_PREFIX = "vinodeck-pull"
CONVERTER_CONTAINER_PREFIX = "vinodeck-converter"
DEFAULT_START_TIMEOUT = 600


def _xdg(variable: str, fallback: str) -> Path:
    value = os.environ.get(variable, "").strip()
    return Path(value).expanduser() if value else Path.home() / fallback


def config_dir() -> Path:
    override = os.environ.get("VINODECK_CONFIG_DIR", "").strip()
    return Path(override).expanduser() if override else _xdg("XDG_CONFIG_HOME", ".config") / APP_ID


def cache_dir() -> Path:
    override = os.environ.get("VINODECK_CACHE_DIR", "").strip()
    return Path(override).expanduser() if override else _xdg("XDG_CACHE_HOME", ".cache") / APP_ID


def data_dir() -> Path:
    override = os.environ.get("VINODECK_DATA_DIR", "").strip()
    return Path(override).expanduser() if override else _xdg("XDG_DATA_HOME", ".local/share") / APP_ID


def state_file() -> Path:
    return config_dir() / "state.json"


def catalog_cache_file() -> Path:
    return cache_dir() / "catalog.json"


def model_details_cache_file() -> Path:
    return cache_dir() / "model_details.json"


def deployment_dir() -> Path:
    return data_dir() / "deployment"


def conversions_dir() -> Path:
    return data_dir() / "conversions"


def converter_cache_dir() -> Path:
    return cache_dir() / "converter"


def default_models_dir() -> str:
    for variable in ("VINODECK_MODELS_DIR", "OPENVINO_MODELS_DIR"):
        value = os.environ.get(variable, "").strip()
        if value:
            return os.path.abspath(os.path.expanduser(value))
    return os.path.abspath(os.path.expanduser("~/models"))


def start_timeout() -> int:
    """Seconds to wait for models to load; override with VINODECK_START_TIMEOUT (tests use a small value)."""
    try:
        return max(1, int(os.environ.get("VINODECK_START_TIMEOUT", str(DEFAULT_START_TIMEOUT))))
    except ValueError:
        return DEFAULT_START_TIMEOUT


ACCELERATORS = ("CPU", "GPU", "NPU", "MULTI")
DEFAULT_ROW_MODE = "CPU"


@dataclass
class Settings:
    language: str = ""  # "" follows the system locale
    theme: str = "dark"  # system | light | dark
    port: int = DEFAULT_PORT
    localhost_only: bool = True
    verbose: bool = False
    image: str = DEFAULT_IMAGE
    converter_image_custom: str = ""
    models_dir: str = field(default_factory=default_models_dir)
    rows: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.normalize()

    @property
    def converter_image(self) -> str:
        """Effective converter image; an empty override follows the VinoDeck version."""
        return self.converter_image_custom or DEFAULT_CONVERTER_IMAGE

    @converter_image.setter
    def converter_image(self, value: str) -> None:
        value = (value or "").strip()
        if not value or value == DEFAULT_CONVERTER_IMAGE or is_official_converter_image(value):
            self.converter_image_custom = ""
        else:
            self.converter_image_custom = value

    def normalize(self) -> None:
        if self.theme not in ("system", "light", "dark"):
            self.theme = "dark"
        if self.language not in ("", "system", "ru", "en"):
            self.language = ""
        try:
            self.port = int(self.port)
        except (TypeError, ValueError):
            self.port = DEFAULT_PORT
        if not (1024 <= self.port <= 65535):
            self.port = DEFAULT_PORT
        self.localhost_only = bool(self.localhost_only)
        self.verbose = bool(self.verbose)
        self.image = (self.image or DEFAULT_IMAGE).strip() or DEFAULT_IMAGE
        custom = (self.converter_image_custom or "").strip()
        # Official versioned tags were previously saved as defaults; drop them so an
        # application update switches to the matching converter image automatically.
        if not custom or custom == DEFAULT_CONVERTER_IMAGE or is_official_converter_image(custom):
            self.converter_image_custom = ""
        else:
            self.converter_image_custom = custom
        self.models_dir = os.path.abspath(os.path.expanduser(str(self.models_dir or default_models_dir())))
        rows: list[dict] = []
        seen: set[str] = set()
        for item in self.rows or []:
            if not isinstance(item, dict):
                continue
            path = str(item.get("path", "")).strip().strip("/")
            if not path or path in seen:
                continue
            mode = str(item.get("mode", DEFAULT_ROW_MODE)).upper()
            if mode not in ACCELERATORS:
                mode = DEFAULT_ROW_MODE
            row: dict = {"path": path, "mode": mode}
            alias = sanitize_alias(item.get("alias", ""))
            if alias:
                row["alias"] = alias
            options = compact_model_options(item.get("options"))
            if options:
                row["options"] = options
            rows.append(row)
            seen.add(path)
        self.rows = rows

    def to_dict(self) -> dict:
        data = asdict(self)
        custom = data.pop("converter_image_custom", "")
        data["converter_image"] = custom
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> "Settings":
        if not isinstance(raw, dict):
            return cls()
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        data = {k: v for k, v in raw.items() if k in known}
        stored_converter = raw.get("converter_image")
        if isinstance(stored_converter, str) and stored_converter.strip():
            data["converter_image_custom"] = stored_converter
        # An empty stored models_dir means "use the default", which may have moved since.
        if not data.get("models_dir"):
            data.pop("models_dir", None)
        return cls(**data)

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        target = path or state_file()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        return cls.from_dict(raw)

    def save(self, path: Path | None = None) -> None:
        target = path or state_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False, prefix=".state-") as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, target)

    # --- convenience helpers -------------------------------------------------
    def add_row(self, path: str, mode: str = DEFAULT_ROW_MODE, options: dict | None = None,
                alias: str = "") -> bool:
        path = path.strip("/")
        if not path or any(row["path"] == path for row in self.rows):
            return False
        row = {"path": path, "mode": mode if mode in ACCELERATORS else DEFAULT_ROW_MODE}
        alias = sanitize_alias(alias)
        if alias:
            row["alias"] = alias
        compact = compact_model_options(options)
        if compact:
            row["options"] = compact
        self.rows.append(row)
        return True

    def set_row_alias(self, path: str, alias: str) -> None:
        alias = sanitize_alias(alias)
        for row in self.rows:
            if row["path"] == path:
                if alias:
                    row["alias"] = alias
                else:
                    row.pop("alias", None)
                return

    def row_alias(self, path: str) -> str:
        row = next((r for r in self.rows if r["path"] == path), None)
        return sanitize_alias(row.get("alias", "")) if row else ""

    def set_row_options(self, path: str, options: dict) -> None:
        for row in self.rows:
            if row["path"] == path:
                compact = compact_model_options(options)
                if compact:
                    row["options"] = compact
                else:
                    row.pop("options", None)
                return

    def row_options(self, path: str) -> dict:
        row = next((r for r in self.rows if r["path"] == path), None)
        return normalize_model_options(row.get("options") if row else None)

    def remove_row(self, path: str) -> None:
        self.rows = [row for row in self.rows if row["path"] != path]

    def set_row_mode(self, path: str, mode: str) -> None:
        for row in self.rows:
            if row["path"] == path and mode in ACCELERATORS:
                row["mode"] = mode

    def prune_missing(self, models_dir: str | os.PathLike | None = None) -> list[str]:
        """Drop rows whose folders no longer exist; return removed paths."""
        base = Path(models_dir or self.models_dir)
        keep, removed = [], []
        for row in self.rows:
            if (base / row["path"]).is_dir():
                keep.append(row)
            else:
                removed.append(row["path"])
        self.rows = keep
        return removed

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir)

    def base_url(self, host: str = "127.0.0.1") -> str:
        return f"http://{host}:{self.port}"
