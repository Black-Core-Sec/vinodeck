"""Model conversion to OpenVINO IR through a one-shot Docker container.

The host application never runs optimum-cli itself: it parses the source, prepares a
small job folder, runs the converter image with read-only input, and atomically
publishes the validated IR folder into the local model library.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from . import config
from .config import CONVERTER_CONTAINER_PREFIX
from .i18n import tr
from .models import is_within
from .runtime import friendly_docker_error
from .util import command_preview, human_size

EVENT_PREFIX = "@@VINODECK@@ "
TASK_OPTIONS: tuple[tuple[str, str], ...] = (
    ("", "Auto-detect"),
    ("text-generation-with-past", "Text generation"),
    ("image-text-to-text", "Vision-Language"),
    ("feature-extraction", "Embeddings"),
    ("automatic-speech-recognition", "Speech-to-Text"),
    ("text-to-image", "Image generation"),
    ("image-to-image", "Image editing"),
    ("text-to-speech", "Text-to-Speech"),
)
WEIGHT_FORMATS: tuple[tuple[str, str], ...] = (
    ("int4", "INT4 (recommended)"),
    ("int8", "INT8"),
    ("fp16", "FP16"),
    ("bf16", "BF16"),
    ("fp32", "FP32"),
)
TASK_VALUES = tuple(value for value, _label in TASK_OPTIONS)
WEIGHT_FORMAT_VALUES = tuple(value for value, _label in WEIGHT_FORMATS)

SOURCE_KINDS = ("folder", "gguf", "hf_repo", "hf_file")
_REPO_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"}
MIN_FREE_DISK = 2 * 1024 ** 3
WARN_FREE_DISK = 10 * 1024 ** 3


class ConversionError(RuntimeError):
    """User-facing conversion error."""


@dataclass(frozen=True)
class ConversionSource:
    raw: str
    kind: str  # folder | gguf | hf_repo | hf_file
    path: str = ""
    repo_id: str = ""
    revision: str = ""
    filename: str = ""
    subfolder: str = ""

    @classmethod
    def from_dict(cls, raw: dict) -> "ConversionSource":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class ConversionPlan:
    source: ConversionSource
    model_name: str
    task: str = ""
    weight_format: str = "int4"
    group_size: int = 0
    ratio: float = 0.0
    file: str = ""
    allow_pickle: bool = False

    @property
    def destination(self) -> str:
        return f"OpenVINO/{self.model_name}"


@dataclass
class ConversionJob:
    id: str
    source: dict
    model_name: str
    task: str
    weight_format: str
    group_size: int
    ratio: float
    file: str
    models_dir: str
    destination: str
    created_at: float
    status: str = "queued"
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    allow_pickle: bool = False

    def source_obj(self) -> ConversionSource:
        return ConversionSource.from_dict(self.source if isinstance(self.source, dict) else {})

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "ConversionJob":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        data = {k: v for k, v in raw.items() if k in known}
        if not data.get("id") or not data.get("model_name") or not data.get("models_dir"):
            raise ValueError("incomplete conversion job")
        data.setdefault("created_at", 0.0)
        data.setdefault("task", "")
        data.setdefault("weight_format", "int4")
        data.setdefault("group_size", 0)
        data.setdefault("ratio", 0.0)
        data.setdefault("file", "")
        data.setdefault("allow_pickle", False)
        data.setdefault("destination", f"OpenVINO/{data['model_name']}")
        return cls(**data)


# --------------------------------------------------------------------------- parsing
def _repo_part(value: str) -> bool:
    return bool(_REPO_PART_RE.match(value or "")) and value not in (".", "..")


def _split_revision(text: str) -> tuple[str, str]:
    """Split an optional ``@revision`` suffix from a bare HF repository id."""
    if "@" in text:
        body, revision = text.rsplit("@", 1)
        if body and revision:
            return body, revision
    return text, ""


def _hf_url_source(raw: str) -> ConversionSource:
    candidate = raw if "://" in raw else "https://" + raw
    parts = urlsplit(candidate)
    host = (parts.hostname or "").lower()
    if host not in _HF_HOSTS:
        raise ConversionError(tr("Only Hugging Face links are supported: {url}").format(url=raw))
    segments = [unquote(part) for part in parts.path.split("/") if part]
    if segments and segments[0] == "datasets":
        raise ConversionError(tr("Dataset links are not supported. Use a model repository or a GGUF file."))
    if len(segments) < 2 or not _repo_part(segments[0]):
        raise ConversionError(tr("Enter a Hugging Face repository link such as https://huggingface.co/org/model."))
    repo_name = segments[1]
    revision = ""
    if "@" in repo_name:
        repo_name, url_revision = repo_name.rsplit("@", 1)
        if not url_revision:
            raise ConversionError(tr("Enter a Hugging Face repository link such as https://huggingface.co/org/model."))
        revision = url_revision
    if not _repo_part(repo_name):
        raise ConversionError(tr("Enter a Hugging Face repository link such as https://huggingface.co/org/model."))
    repo_id = f"{segments[0]}/{repo_name}"
    rest = segments[2:]
    subfolder = ""
    filename = ""
    if rest:
        kind_word = rest[0].lower()
        if kind_word == "tree" and len(rest) >= 2:
            revision = rest[1]
            subfolder = "/".join(rest[2:])
        elif kind_word in ("blob", "resolve") and len(rest) >= 3:
            revision = rest[1]
            filename = "/".join(rest[2:])
        else:
            raise ConversionError(tr("Unsupported Hugging Face link. Use the repository page or a file link."))
    if filename:
        if not filename.lower().endswith(".gguf"):
            raise ConversionError(tr("Only direct links to GGUF files are supported. Link the repository for "
                                     "regular model conversion."))
        return ConversionSource(raw=raw, kind="hf_file", repo_id=repo_id, revision=revision, filename=filename)
    return ConversionSource(raw=raw, kind="hf_repo", repo_id=repo_id, revision=revision, subfolder=subfolder)


def parse_source(value: str) -> ConversionSource:
    """Classify user input as a local folder/GGUF file or a Hugging Face repository/file."""
    raw = str(value or "").strip()
    if not raw:
        raise ConversionError(tr("Enter a model source: a local folder, a GGUF file, or a Hugging Face link."))

    if raw.lower().startswith("file://"):
        local_text = unquote(urlsplit(raw).path)
        candidate = Path(os.path.abspath(local_text))
        if candidate.is_dir():
            return ConversionSource(raw=raw, kind="folder", path=str(candidate))
        if candidate.is_file() and candidate.suffix.lower() == ".gguf":
            return ConversionSource(raw=raw, kind="gguf", path=str(candidate))
        raise ConversionError(tr("Path not found or not a folder/GGUF file: {path}").format(path=raw))

    looks_local = raw.startswith(("/", "~", "./", "../")) or os.path.isabs(raw)
    expanded = Path(os.path.expanduser(raw))
    if looks_local or expanded.exists():
        candidate = Path(os.path.abspath(expanded))
        if candidate.is_dir():
            return ConversionSource(raw=raw, kind="folder", path=str(candidate))
        if candidate.is_file():
            if candidate.suffix.lower() == ".gguf":
                return ConversionSource(raw=raw, kind="gguf", path=str(candidate))
            raise ConversionError(tr("Only GGUF files can be converted directly. Choose a model folder or a GGUF "
                                     "file."))
        raise ConversionError(tr("Path not found: {path}").format(path=raw))

    lowered = raw.lower()
    if lowered.startswith(("http://", "https://", "www.huggingface.co/", "huggingface.co/", "hf.co/",
                           "www.hf.co/")):
        return _hf_url_source(raw)

    body, revision = _split_revision(raw.rstrip("/"))
    segments = [segment for segment in body.split("/") if segment]
    if len(segments) >= 2 and _repo_part(segments[0]) and _repo_part(segments[1]):
        if len(segments) == 2:
            return ConversionSource(raw=raw, kind="hf_repo", repo_id="/".join(segments), revision=revision)
        if segments[-1].lower().endswith(".gguf"):
            return ConversionSource(raw=raw, kind="hf_file", repo_id="/".join(segments[:2]), revision=revision,
                                    filename="/".join(segments[2:]))
    raise ConversionError(tr("Unrecognized source. Use a local path or a Hugging Face repository link."))


def validate_source(source: ConversionSource) -> None:
    """Check local sources before starting a potentially long container job."""
    if source.kind == "folder":
        folder = Path(source.path)
        if not folder.is_dir():
            raise ConversionError(tr("Folder not found: {path}").format(path=source.path))
        try:
            names = set(os.listdir(folder))
        except OSError as exc:
            raise ConversionError(tr("Cannot read folder {path}: {error}").format(path=source.path, error=exc)) from exc
        if "graph.pbtxt" in names:
            raise ConversionError(tr("This folder is already a MediaPipe graph for OVMS; conversion is not needed."))
        openvino_xml = [name for name in names
                        if name.endswith(".xml") and (name.startswith("openvino") or name.endswith("_model.xml"))]
        if openvino_xml:
            raise ConversionError(tr("This folder already contains OpenVINO IR files; conversion is not needed."))
        if "config.json" not in names and "model_index.json" not in names:
            raise ConversionError(tr("The folder does not look like a Hugging Face model: config.json was not found."))
    elif source.kind == "gguf":
        target = Path(source.path)
        if not target.is_file():
            raise ConversionError(tr("GGUF file not found: {path}").format(path=source.path))
        if target.suffix.lower() != ".gguf":
            raise ConversionError(tr("Expected a .gguf file: {path}").format(path=source.path))
        try:
            with target.open("rb") as handle:
                magic = handle.read(4)
        except OSError as exc:
            raise ConversionError(tr("Cannot read {path}: {error}").format(path=source.path, error=exc)) from exc
        if magic != b"GGUF":
            raise ConversionError(tr("{path} is not a valid GGUF file.").format(path=source.path))
    elif source.kind == "hf_repo":
        if not source.repo_id:
            raise ConversionError(tr("Hugging Face repository id is missing."))
    elif source.kind == "hf_file":
        if not source.repo_id or not source.filename.lower().endswith(".gguf"):
            raise ConversionError(tr("Only direct links to GGUF files are supported."))
    else:
        raise ConversionError(tr("Unsupported model source."))


# --------------------------------------------------------------------------- naming / plans
def normalize_model_name(value: str) -> str:
    """Sanitize a model folder name and add the conventional -ov suffix."""
    text = str(value or "").strip().strip("/\\")
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    if not clean:
        raise ConversionError(tr("Enter a model name."))
    base = clean[:-3] if clean.lower().endswith("-ov") else clean
    base = base[:61].rstrip("._-") or "model"
    return base + "-ov"


def default_model_name(source: ConversionSource) -> str:
    if source.kind == "folder":
        base = Path(source.path).name
    elif source.kind == "gguf":
        base = Path(source.path).stem
    elif source.kind == "hf_file":
        base = Path(source.filename).stem
    else:
        base = source.repo_id.rsplit("/", 1)[-1]
    return normalize_model_name(base or "model")


def normalize_repo_file(value: str) -> str:
    text = str(value or "").strip().replace("\\", "/").strip("/")
    if not text:
        return ""
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ConversionError(tr("Invalid path inside the repository."))
    if any(ch in text for ch in "\x00\r\n"):
        raise ConversionError(tr("Invalid path inside the repository."))
    return "/".join(parts)


def make_plan(source: ConversionSource, model_name: str = "", *, task: str = "",
              weight_format: str = "int4", group_size: int = 0, ratio: float = 0.0,
              file: str = "", allow_pickle: bool = False) -> ConversionPlan:
    validate_source(source)
    name = normalize_model_name(model_name) if str(model_name or "").strip() else default_model_name(source)
    task = str(task or "").strip()
    if task not in TASK_VALUES:
        raise ConversionError(tr("Unsupported conversion task: {task}").format(task=task))
    weight_format = str(weight_format or "int4").strip().lower()
    if weight_format not in WEIGHT_FORMAT_VALUES:
        raise ConversionError(tr("Unsupported weight format: {format}").format(format=weight_format))
    try:
        group = int(group_size or 0)
    except (TypeError, ValueError) as exc:
        raise ConversionError(tr("Group size must be a number.")) from exc
    if group != 0 and (group < 32 or group > 256):
        raise ConversionError(tr("Group size must be between 32 and 256, or 0 for auto."))
    try:
        ratio_value = float(ratio or 0.0)
    except (TypeError, ValueError) as exc:
        raise ConversionError(tr("Ratio must be a number between 0 and 1.")) from exc
    if ratio_value < 0 or ratio_value > 1:
        raise ConversionError(tr("Ratio must be between 0 and 1, or 0 for auto."))
    repo_file = normalize_repo_file(file)
    if repo_file and source.kind != "hf_repo":
        raise ConversionError(tr("A repository file can only be specified for a Hugging Face repository."))
    if repo_file and not repo_file.lower().endswith(".gguf"):
        raise ConversionError(tr("The repository file must be a .gguf file."))
    is_gguf = source.kind in ("gguf", "hf_file") or bool(repo_file)
    if is_gguf and task and task != "text-generation-with-past":
        if task == "image-text-to-text":
            raise ConversionError(tr("GGUF conversion of multimodal/VLM models is not supported. Convert the "
                                     "Hugging Face repository instead."))
        raise ConversionError(tr("GGUF conversion supports text-generation models only "
                                 "(task text-generation-with-past)."))
    return ConversionPlan(source=source, model_name=name, task=task, weight_format=weight_format,
                          group_size=group, ratio=ratio_value, file=repo_file,
                          allow_pickle=bool(allow_pickle))


# --------------------------------------------------------------------------- jobs / paths
def job_dir(job_id: str) -> Path:
    return config.conversions_dir() / job_id


def staging_root(models_dir: str, job_id: str) -> Path:
    return Path(models_dir) / ".vinodeck-tmp" / job_id


def staging_model_dir(models_dir: str, job_id: str) -> Path:
    return staging_root(models_dir, job_id) / "model"


def job_log_file(job_id: str) -> Path:
    return job_dir(job_id) / "log.txt"


def job_result_file(job_id: str) -> Path:
    return job_dir(job_id) / "result.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_job(job: ConversionJob) -> None:
    _write_json(job_dir(job.id) / "job.json", job.to_dict())


def load_job(job_id: str) -> ConversionJob | None:
    try:
        raw = json.loads((job_dir(job_id) / "job.json").read_text(encoding="utf-8"))
        return ConversionJob.from_dict(raw)
    except (OSError, ValueError, TypeError):
        return None


def list_jobs(limit: int = 20) -> list[ConversionJob]:
    base = config.conversions_dir()
    if not base.is_dir():
        return []
    jobs: list[ConversionJob] = []
    try:
        entries = list(base.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir():
            continue
        job = load_job(entry.name)
        if job is not None:
            jobs.append(job)
    jobs.sort(key=lambda item: item.created_at, reverse=True)
    return jobs[:limit]


def request_for_job(job: ConversionJob) -> dict:
    source = job.source_obj()
    if source.kind == "folder":
        source_req: dict[str, Any] = {"kind": "local_dir", "path": "/input"}
    elif source.kind == "gguf":
        source_req = {"kind": "local_file", "path": "/input/model.gguf"}
    elif source.kind == "hf_repo":
        source_req = {"kind": "hf_repo", "repo_id": source.repo_id, "revision": source.revision,
                      "subfolder": source.subfolder, "file": job.file}
    else:
        source_req = {"kind": "hf_file", "repo_id": source.repo_id, "revision": source.revision,
                      "filename": source.filename}
    request: dict[str, Any] = {
        "source": source_req,
        "task": job.task,
        "weight_format": job.weight_format,
        "group_size": int(job.group_size or 0),
        "ratio": float(job.ratio or 0.0),
        "allow_pickle": bool(job.allow_pickle),
        "output_dir": "/output/model",
        "cache_dir": "/cache/hf",
        "result_path": f"/job/{job_result_file(job.id).name}",
    }
    return request


def source_volume_for_job(job: ConversionJob) -> tuple[str, str, str] | None:
    source = job.source_obj()
    if source.kind == "folder":
        return source.path, "/input", "ro,z"
    if source.kind == "gguf":
        return source.path, "/input/model.gguf", "ro,z"
    return None


def create_job(plan: ConversionPlan, models_dir: str | os.PathLike,
               job_id: str | None = None) -> ConversionJob:
    base = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    destination = base / plan.destination
    if not is_within(base, destination):
        raise ConversionError(tr("The output folder must be inside the model library."))
    if destination.exists():
        raise ConversionError(tr("A model already exists at {path}. Choose another name.").format(path=plan.destination))

    identifier = job_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    while job_dir(identifier).exists():
        identifier = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job = ConversionJob(
        id=identifier,
        source=asdict(plan.source),
        model_name=plan.model_name,
        task=plan.task,
        weight_format=plan.weight_format,
        group_size=int(plan.group_size or 0),
        ratio=float(plan.ratio or 0.0),
        file=plan.file,
        allow_pickle=bool(plan.allow_pickle),
        models_dir=str(base),
        destination=plan.destination,
        created_at=time.time(),
    )
    try:
        base.mkdir(parents=True, exist_ok=True)
        config.conversions_dir().mkdir(parents=True, exist_ok=True)
        staging_root(str(base), identifier).mkdir(parents=True, exist_ok=True)
        config.converter_cache_dir().mkdir(parents=True, exist_ok=True)
        job_path = job_dir(identifier)
        job_path.mkdir(parents=True, exist_ok=True)
        _write_json(job_path / "request.json", request_for_job(job))
        save_job(job)
    except OSError as exc:
        cleanup_staging(str(base), identifier)
        shutil.rmtree(job_dir(identifier), ignore_errors=True)
        raise ConversionError(tr("Could not prepare conversion job: {error}").format(error=exc)) from exc
    return job


def cleanup_staging(models_dir: str, job_id: str) -> None:
    root = Path(models_dir) / ".vinodeck-tmp"
    target = root / job_id
    if is_within(root, target):
        shutil.rmtree(target, ignore_errors=True)
        try:
            root.rmdir()
        except OSError:
            pass


def parse_event_line(line: str) -> dict | None:
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        payload = json.loads(line[len(EVENT_PREFIX):])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def validate_openvino_output(folder: str | os.PathLike) -> None:
    target = Path(folder)
    if not target.is_dir():
        raise ConversionError(tr("The converter finished without producing an output folder."))
    xml_files = list(target.rglob("*.xml"))
    bin_files = list(target.rglob("*.bin"))
    if not xml_files or not bin_files:
        raise ConversionError(tr("The output does not contain OpenVINO IR files (.xml + .bin)."))


def run_conversion(task, runtime, settings, job: ConversionJob) -> ConversionJob:
    """Run a prepared conversion job through the converter container and publish its result."""
    base = Path(job.models_dir)
    if not is_within(base, base / job.destination):
        raise ConversionError(tr("The output folder must be inside the model library."))
    target = base / job.destination
    if target.exists():
        raise ConversionError(tr("A model already exists at {path}. Choose another name.").format(path=job.destination))

    work_dir = job_dir(job.id)
    staging = staging_root(job.models_dir, job.id)
    staging_model = staging_model_dir(job.models_dir, job.id)
    cache_dir = config.converter_cache_dir()
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        staging.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_json(work_dir / "request.json", request_for_job(job))
    except OSError as exc:
        message = tr("Could not prepare conversion job: {error}").format(error=exc)
        job.status = "failed"
        job.error = message
        job.finished_at = time.time()
        save_job(job)
        raise ConversionError(message) from exc

    job.status = "running"
    job.error = ""
    job.started_at = time.time()
    save_job(job)

    log_path = job_log_file(job.id)
    log_handle = log_path.open("a", encoding="utf-8")
    last_stage = ""
    tail: list[str] = []

    def record(text: str) -> None:
        log_handle.write(text + "\n")
        log_handle.flush()

    def on_line(line: str) -> None:
        nonlocal last_stage
        record(line)
        event = parse_event_line(line)
        if event is not None:
            kind = event.get("type")
            if kind == "progress":
                percent = event.get("percent")
                if isinstance(percent, (int, float)):
                    task.set_progress(int(percent))
                return
            if kind == "stage":
                message = str(event.get("message") or "").strip()
                if message and message != last_stage:
                    last_stage = message
                    task.write(message, "info")
                return
            if kind == "log":
                message = str(event.get("message") or "").strip()
                if message:
                    level = str(event.get("level") or "info")
                    task.write(message, level if level in ("info", "warn", "err", "ok", "head", "cmd") else "info")
                return
            if kind == "error":
                message = str(event.get("message") or "").strip()
                if message:
                    task.err(message)
                return
            return
        stripped = line.strip()
        if not stripped:
            return
        tail.append(stripped)
        if len(tail) > 12:
            tail.pop(0)
        task.info(stripped)

    try:
        image = settings.converter_image
        cmd = runtime.converter_cmd(
            name=f"{CONVERTER_CONTAINER_PREFIX}-{job.id}", image=image,
            job_dir=str(work_dir), staging_dir=str(staging), cache_dir=str(cache_dir),
            source_volume=source_volume_for_job(job),
        )
        shown = command_preview(cmd)
        record("$ " + shown)
        task.cmd("$ " + shown)
        task.head(tr("Converting {name}").format(name=job.model_name))
        task.set_progress(0)
        rc = task.run_cmd(cmd, on_line=on_line)

        if task.cancelled():
            job.status = "cancelled"
            job.error = tr("Cancelled")
            job.finished_at = time.time()
            save_job(job)
            cleanup_staging(job.models_dir, job.id)
            raise ConversionError(job.error)

        result: dict = {}
        result_path = job_result_file(job.id)
        if result_path.is_file():
            try:
                loaded = json.loads(result_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    result = loaded
            except (OSError, ValueError):
                result = {}

        if rc != 0 or not result.get("ok"):
            raw_error = str(result.get("error") or "").strip()
            joined_tail = "\n".join(tail[-8:])
            friendly = friendly_docker_error(joined_tail)
            if raw_error:
                message = raw_error
            elif friendly != tr("Docker command failed."):
                message = friendly
            elif tail:
                message = f"{tr('Converter failed.')} {tail[-1]}"
            else:
                message = tr("Converter exited with code {code}.").format(code=rc)
            job.status = "failed"
            job.error = message
            job.finished_at = time.time()
            save_job(job)
            cleanup_staging(job.models_dir, job.id)
            raise ConversionError(message)

        validate_openvino_output(staging_model)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ConversionError(tr("A model already exists at {path}. Choose another name.").format(
                path=job.destination))
        try:
            staging_model.rename(target)
        except OSError as exc:
            raise ConversionError(tr("Could not publish the converted model: {error}").format(error=exc)) from exc
        cleanup_staging(job.models_dir, job.id)

        job.status = "done"
        job.error = ""
        job.finished_at = time.time()
        save_job(job)
        task.set_progress(100)
        task.ok(tr("Converted {name} to {path}").format(name=job.model_name, path=job.destination))
        record(f"done: {job.destination}")
        return job
    except ConversionError as exc:
        if job.status not in ("failed", "cancelled"):
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = time.time()
            save_job(job)
        cleanup_staging(job.models_dir, job.id)
        raise
    except Exception as exc:
        message = tr("Conversion failed: {error}").format(error=exc)
        job.status = "failed"
        job.error = message
        job.finished_at = time.time()
        save_job(job)
        cleanup_staging(job.models_dir, job.id)
        raise ConversionError(message) from exc
    finally:
        log_handle.close()


def job_status_text(job: ConversionJob) -> str:
    """Human-readable status line for the recent conversions list."""
    if job.status == "done":
        return tr("Done · {path}").format(path=job.destination)
    if job.status == "failed":
        return tr("Failed · {error}").format(error=job.error or tr("unknown error"))
    if job.status == "cancelled":
        return tr("Cancelled")
    if job.status == "running":
        return tr("Running")
    return tr("Queued")


def check_disk_space(models_dir: str | os.PathLike) -> str:
    """Raise when free space is critically low; return a warning for moderately low space."""
    probe = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return ""
    if usage.free < MIN_FREE_DISK:
        raise ConversionError(tr("Not enough free disk space: {free} available, at least {need} is required for "
                                 "conversion.").format(free=human_size(usage.free), need=human_size(MIN_FREE_DISK)))
    if usage.free < WARN_FREE_DISK:
        return tr("Low disk space: {free} available. Conversion may fail if the model and temporary files exceed "
                  "this.").format(free=human_size(usage.free))
    return ""


def converter_image_hint(image: str) -> str:
    return tr("The converter image “{image}” contains optimum-cli and OpenVINO conversion tools. "
              "It is pulled on demand and can be replaced in Settings.").format(image=image)


def size_for_display(path: str | os.PathLike) -> str:
    """Small helper for showing the size of a finished model folder."""
    target = Path(path)
    total = 0
    if target.is_dir():
        for root, _dirs, files in os.walk(target):
            for filename in files:
                try:
                    total += os.path.getsize(os.path.join(root, filename))
                except OSError:
                    pass
    return human_size(total)
