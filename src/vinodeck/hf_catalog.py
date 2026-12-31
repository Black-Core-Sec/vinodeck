"""Hugging Face OpenVINO catalog: fetching, normalising, caching and details (size)."""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from .capabilities import ModelCapabilities, capabilities_from_files, catalog_capabilities
from .config import catalog_cache_file, model_details_cache_file
from .i18n import tr
from .models import CATEGORIES, detect_category, detect_quant, task_for_category
from .util import shorten

HF_API = "https://huggingface.co/api/models"
HF_MODEL_PAGE = "https://huggingface.co/{repo_id}"
CACHE_TTL = 6 * 3600
DETAILS_TTL = 7 * 24 * 3600


class CatalogError(RuntimeError):
    """Hugging Face catalog or details could not be fetched."""


@dataclass
class CatalogModel:
    id: str
    author: str
    name: str
    pipeline: str = ""
    tags: list[str] = field(default_factory=list)
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    category: str = "other"
    quant: str = "—"
    quant_variant: str = ""
    task: str | None = None
    size_bytes: int | None = None
    gated: bool = False
    official: bool = True
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    installed: bool = False  # UI state: folder already exists in the local library

    @property
    def quant_title(self) -> str:
        if not self.quant or self.quant == "—":
            return "—"
        return f"{self.quant} {self.quant_variant}".strip() if self.quant_variant else self.quant

    @property
    def page_url(self) -> str:
        return HF_MODEL_PAGE.format(repo_id=self.id)

    @property
    def category_text(self) -> str:
        from .models import category_label

        return category_label(self.category)

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["capabilities"] = self.capabilities.to_dict()
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "CatalogModel":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        data = {k: v for k, v in raw.items() if k in known}
        if "capabilities" in data:
            data["capabilities"] = ModelCapabilities.from_dict(data["capabilities"])
        if not data.get("id"):
            raise ValueError("catalog entry without id")
        return cls(**data)


def normalize_model(raw: dict, official: bool, details: dict | None = None) -> CatalogModel:
    repo_id = str(raw.get("id") or raw.get("modelId") or "").strip()
    author = str(raw.get("author") or (repo_id.split("/")[0] if "/" in repo_id else "")).strip()
    name = repo_id.rsplit("/", 1)[-1]
    tags = [str(t) for t in (raw.get("tags") or []) if isinstance(t, str)]
    pipeline = str(raw.get("pipeline_tag") or "")
    category = detect_category(repo_id, pipeline or None, tags)
    quant, variant = detect_quant(name)
    model = CatalogModel(
        id=repo_id, author=author, name=name, pipeline=pipeline, tags=tags,
        downloads=int(raw.get("downloads") or 0), likes=int(raw.get("likes") or 0),
        last_modified=str(raw.get("lastModified") or raw.get("last_modified") or ""),
        category=category, quant=quant or "—", quant_variant=variant,
        task=task_for_category(category), size_bytes=None, gated=bool(raw.get("gated")),
        official=official,
    )
    file_caps: dict = {}
    if details and repo_id in details:
        entry = details[repo_id]
        if isinstance(entry, dict):
            size = entry.get("size")
            if isinstance(size, int) and size > 0:
                model.size_bytes = size
            model.gated = bool(entry.get("gated", model.gated))
            if isinstance(entry.get("capabilities"), dict):
                file_caps = entry["capabilities"]
    model.capabilities = catalog_capabilities(
        repo_id, category, tags, mtp=bool(file_caps.get("mtp")),
    )
    if file_caps.get("draft") in ("dflash", "eagle3"):
        model.capabilities.draft = str(file_caps["draft"])
    return model


def _atomic_write(path: Path, payload: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, prefix=".cache-") as tmp:
            json.dump(payload, tmp, ensure_ascii=False)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, path)
    except OSError:
        pass


# --- details cache (sizes) ----------------------------------------------------
def load_details() -> dict:
    try:
        raw = json.loads(model_details_cache_file().read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_detail(repo_id: str, size_bytes: int | None, gated: bool = False,
                capabilities: dict | None = None) -> None:
    details = load_details()
    entry: dict = {"size": size_bytes, "gated": gated, "fetched_at": time.time()}
    if capabilities is not None:
        entry["capabilities"] = dict(capabilities)
    details[repo_id] = entry
    _atomic_write(model_details_cache_file(), details)


def detail_capabilities(entry: dict | None) -> dict | None:
    """File-derived capabilities stored with a details cache entry.

    Returns None for old cache entries written before capability detection existed, so callers can
    refresh them even when the repository size is already known.
    """
    if not isinstance(entry, dict):
        return None
    caps = entry.get("capabilities")
    return caps if isinstance(caps, dict) else None


def cached_detail(repo_id: str, details: dict | None = None, ttl: int = DETAILS_TTL) -> dict | None:
    cache = load_details() if details is None else details
    entry = cache.get(repo_id)
    if isinstance(entry, dict) and time.time() - float(entry.get("fetched_at", 0)) < ttl:
        return entry
    return None


def fetch_model_details(repo_id: str, use_cache: bool = True) -> dict:
    """Fetch repository file sizes from Hugging Face. Returns {'size': int|None, 'gated': bool}."""
    if use_cache:
        cached = cached_detail(repo_id)
        if cached is not None:
            result: dict = {"size": cached.get("size"), "gated": bool(cached.get("gated"))}
            caps = detail_capabilities(cached)
            if caps is not None:
                result["capabilities"] = caps
            return result
    try:
        response = requests.get(f"{HF_API}/{repo_id}", params={"blobs": "true"}, timeout=20)
    except requests.RequestException as exc:
        raise CatalogError(tr("Could not reach Hugging Face: {error}").format(error=str(exc))) from exc
    if response.status_code in (401, 403):
        save_detail(repo_id, None, gated=True, capabilities={})
        return {"size": None, "gated": True, "capabilities": {}}
    if response.status_code == 404:
        raise CatalogError(tr("Model not found on Hugging Face: {repo}").format(repo=repo_id))
    if response.status_code == 429:
        raise CatalogError(tr("Hugging Face rate limit reached. Try again in a minute."))
    if not response.ok:
        raise CatalogError(tr("Hugging Face returned HTTP {code}.").format(code=response.status_code))
    try:
        raw = response.json()
    except ValueError as exc:
        raise CatalogError(tr("Unexpected response from Hugging Face.")) from exc
    size = 0
    file_names: list[str] = []
    for sibling in raw.get("siblings") or []:
        if not isinstance(sibling, dict):
            continue
        name = sibling.get("name") or sibling.get("rfilename")
        if isinstance(name, str) and name:
            file_names.append(name)
        try:
            size += int(sibling.get("size") or 0)
        except (TypeError, ValueError):
            continue
    size_value = size if size > 0 else None
    gated = bool(raw.get("gated"))
    file_caps = capabilities_from_files(file_names)
    # Store even an empty dict: its presence proves the repository file list was inspected.
    save_detail(repo_id, size_value, gated, capabilities=file_caps)
    return {"size": size_value, "gated": gated, "capabilities": file_caps}


# --- catalog cache ------------------------------------------------------------
def load_catalog_cache() -> dict:
    try:
        raw = json.loads(catalog_cache_file().read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def read_cached_catalog(source: str, ttl: int = CACHE_TTL, allow_stale: bool = False) -> tuple[list[CatalogModel], float] | None:
    """Return (models, age_seconds) from the on-disk cache, or None when missing/expired."""
    entry = load_catalog_cache().get(source)
    if not isinstance(entry, dict):
        return None
    age = time.time() - float(entry.get("fetched_at", 0))
    if age > ttl and not allow_stale:
        return None
    details = load_details()
    models: list[CatalogModel] = []
    for raw in entry.get("models") or []:
        try:
            models.append(normalize_model(raw, official=(source == "official"), details=details))
        except (TypeError, ValueError):
            continue
    return (models, age) if models else None


def fetch_catalog(source: str = "official", timeout: float = 30.0) -> tuple[list[CatalogModel], bool, str]:
    """Fetch a catalog from Hugging Face and cache it.

    Returns (models, from_cache, fetched_at_iso). On network failure a stale cache is used if present.
    """
    if source not in ("official", "community"):
        source = "official"
    if source == "official":
        params = {"author": "OpenVINO", "limit": 1000, "full": "true"}
    else:
        params = {"filter": "openvino", "limit": 500, "sort": "downloads", "direction": -1, "full": "true"}
    error_text = ""
    try:
        response = requests.get(HF_API, params=params, timeout=timeout)
        if response.status_code == 429:
            raise CatalogError(tr("Hugging Face rate limit reached. Try again in a minute."))
        if not response.ok:
            raise CatalogError(tr("Hugging Face returned HTTP {code}.").format(code=response.status_code))
        raw_items = response.json()
        if not isinstance(raw_items, list):
            raise CatalogError(tr("Unexpected response from Hugging Face."))
        details = load_details()
        models: list[CatalogModel] = []
        seen: set[str] = set()
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            repo_id = str(raw.get("id") or "")
            if not repo_id or repo_id in seen:
                continue
            if source == "community" and repo_id.lower().startswith("openvino/"):
                continue
            seen.add(repo_id)
            models.append(normalize_model(raw, official=(source == "official"), details=details))
        if not models:
            raise CatalogError(tr("Hugging Face returned an empty catalog."))
        now = time.time()
        cache = load_catalog_cache()
        cache[source] = {"fetched_at": now, "models": [m.as_dict() for m in models]}
        _atomic_write(catalog_cache_file(), cache)
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(now))
        return models, False, stamp
    except (requests.RequestException, ValueError, CatalogError) as exc:
        error_text = str(exc) if isinstance(exc, CatalogError) else tr("Could not reach Hugging Face: {error}").format(error=str(exc))
    stale = read_cached_catalog(source, ttl=CACHE_TTL, allow_stale=True)
    if stale:
        models, age = stale
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - age))
        return models, True, stamp
    raise CatalogError(error_text)


# --- helpers ------------------------------------------------------------------
def normalize_repo_input(text: str) -> str:
    """Accept 'org/name', a huggingface.co URL, or a trailing slash; return 'org/name' or ''."""
    value = (text or "").strip()
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
        if value.lower().startswith(prefix):
            value = value[len(prefix):]
            break
    value = value.split("?", 1)[0].split("#", 1)[0].strip("/")
    parts = value.split("/")
    if len(parts) != 2:
        return ""
    author, name = parts[0].strip(), parts[1].strip()
    if not author or not name:
        return ""
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    if any(ch not in allowed for ch in author + name):
        return ""
    return f"{author}/{name}"


def model_supports_pull(model: CatalogModel) -> bool:
    return bool(model.task) and model.category in CATEGORIES and CATEGORIES[model.category].task is not None


def catalog_summary(models: list[CatalogModel]) -> str:
    return shorten(", ".join(sorted({m.category_text for m in models})), 120)
