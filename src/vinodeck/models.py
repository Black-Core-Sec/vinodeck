"""Model taxonomy, local model discovery and naming rules."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .capabilities import ModelCapabilities, scan_local_capabilities
from .i18n import tr


@dataclass(frozen=True)
class Category:
    key: str
    label: str
    task: str | None
    pipeline_tags: tuple[str, ...]
    icon: str
    tone: str


# Category key -> metadata. `task` is the value passed to `ovms --pull --task`.
CATEGORIES: dict[str, Category] = {
    "llm": Category("llm", "LLM / Chat", "text_generation", ("text-generation",), "message", "teal"),
    "vlm": Category("vlm", "Vision-Language", "text_generation", ("image-text-to-text",), "image", "blue"),
    "embed": Category("embed", "Embeddings", "embeddings", ("feature-extraction", "sentence-similarity"), "vector", "violet"),
    "rerank": Category("rerank", "Rerank", "rerank", ("text-ranking",), "layers", "amber"),
    "image": Category("image", "Image generation", "image_generation", ("text-to-image", "image-to-image"), "sparkles", "pink"),
    "asr": Category("asr", "Speech-to-Text", "speech2text", ("automatic-speech-recognition",), "mic", "blue"),
    "tts": Category("tts", "Text-to-Speech", "text2speech", ("text-to-speech",), "volume", "green"),
    "cv": Category("cv", "Computer Vision", None, (
        "image-classification", "object-detection", "image-segmentation", "zero-shot-image-classification",
        "zero-shot-object-detection", "mask-generation", "depth-estimation", "video-classification",
    ), "scan", "amber"),
    "other": Category("other", "Other", None, (), "box", "muted"),
}

# Tasks offered for custom repositories, in display order.
TASKS: tuple[tuple[str, str], ...] = (
    ("text_generation", "Text generation"),
    ("embeddings", "Embeddings"),
    ("rerank", "Rerank"),
    ("image_generation", "Image generation"),
    ("speech2text", "Speech-to-Text"),
    ("text2speech", "Text-to-Speech"),
)

_VLM_NAME_MARKERS = (
    "-vl-", "-vl", "llava", "gemma-3", "gemma-4", "qwen2-vl", "qwen2.5-vl", "qwen3-vl",
    "internvl", "minicpm-v", "phi-3-vision", "phi-4-multimodal", "llama-3.2-11b-vision",
    "llama-3.2-90b-vision", "idefics", "paligemma",
)


def category_label(key: str) -> str:
    return tr(CATEGORIES.get(key, CATEGORIES["other"]).label)


def detect_category(repo_id: str, pipeline_tag: str | None = None, tags: list[str] | tuple[str, ...] = ()) -> str:
    """Classify a model using its Hugging Face pipeline tag, tags and repository name."""
    pid = (repo_id or "").lower()
    name = pid.rsplit("/", 1)[-1]
    tag_set = {str(t).lower() for t in (tags or ())}
    pipeline = (pipeline_tag or "").lower()

    # 1. Explicit pipeline metadata wins.
    if pipeline == "image-text-to-text":
        return "vlm"
    if pipeline == "automatic-speech-recognition":
        return "asr"
    if pipeline == "text-to-speech":
        return "tts"
    if pipeline in ("text-to-image", "image-to-image"):
        return "image"
    if pipeline == "text-ranking":
        return "rerank"
    if pipeline in ("feature-extraction", "sentence-similarity"):
        return "embed"
    if pipeline in CATEGORIES["cv"].pipeline_tags:
        return "cv"
    if pipeline == "text-generation":
        if any(marker in name for marker in _VLM_NAME_MARKERS) or "image-text-to-text" in tag_set:
            return "vlm"
        return "llm"

    # 2. Tags often carry the task when pipeline_tag is missing (very common for OpenVINO repos).
    if "feature-extraction" in tag_set or "sentence-similarity" in tag_set or "text-embeddings-inference" in tag_set:
        return "embed"
    if "text-ranking" in tag_set or "cross-encoder" in tag_set or "reranker" in tag_set:
        return "rerank"
    if "automatic-speech-recognition" in tag_set:
        return "asr"
    if "text-to-speech" in tag_set:
        return "tts"
    if "text-to-image" in tag_set or "image-to-image" in tag_set:
        return "image"
    if "image-text-to-text" in tag_set or "vision-language" in tag_set:
        return "vlm"
    if "text-generation" in tag_set:
        return "llm"

    # 3. Name heuristics.
    if "whisper" in name or "parakeet" in name or "paraformer" in name:
        return "asr"
    if any(word in name for word in ("kokoro", "speecht5", "vits", "-tts")):
        return "tts"
    if any(word in name for word in ("embedding", "embed", "bge-", "minilm", "e5-", "gte-", "sentence")):
        return "embed"
    if "rerank" in name or "cross-encoder" in name:
        return "rerank"
    if any(word in name for word in ("flux", "sdxl", "stable-diffusion", "dreamshaper")):
        return "image"
    if any(marker in name for marker in _VLM_NAME_MARKERS):
        return "vlm"
    if any(word in name for word in ("yolo", "resnet", "mobilenet", "sst2", "detection", "segmentation")):
        return "cv"
    if any(word in name for word in ("qwen", "llama", "phi-", "mistral", "gemma", "deepseek", "falcon", "codegen")):
        return "llm"
    return "other"


def detect_quant(repo_id: str) -> tuple[str, str]:
    """Return (base precision, variant) parsed from a repository or folder name."""
    name = (repo_id or "").lower()
    variant = ""
    for marker, label in (("cw", "CW"), ("gq", "GQ"), ("sym", "SYM"), ("asym", "ASYM")):
        if re.search(rf"(?:^|[-_]){marker}(?:$|[-_])", name):
            variant = label
            break
    base = ""
    for pattern, label in (
        (r"mxfp4", "MXFP4"), (r"nf4", "NF4"), (r"w4a16", "W4A16"), (r"int4|i4|w4", "INT4"),
        (r"w8a16", "W8A16"), (r"int8|i8|w8", "INT8"), (r"bf16", "BF16"), (r"fp16|f16", "FP16"),
        (r"fp32|f32", "FP32"),
    ):
        if re.search(rf"(?:^|[-_]){pattern}(?:$|[-_])", name):
            base = label
            break
    return base, variant


def quant_title(repo_or_model: str) -> str:
    base, variant = detect_quant(repo_or_model)
    if not base:
        return "—"
    return f"{base} {variant}".strip() if variant else base


def quant_tone(quant: str) -> str:
    base = quant.split()[0] if quant else ""
    return {"INT4": "green", "INT8": "blue", "FP16": "violet", "FP32": "pink", "NF4": "amber",
            "MXFP4": "amber", "W8A16": "teal", "W4A16": "teal", "BF16": "muted"}.get(base, "muted")


def served_name_for(rel_path: str) -> str:
    """API id for a model folder: 'OpenVINO/Qwen3-1.7B-int4-ov' -> 'Qwen3-1.7B-int4'."""
    base = os.path.basename(str(rel_path).rstrip("/\\"))
    base = re.sub(r"-ov$", "", base, flags=re.I)
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._-")
    return base or "model"


def sanitize_alias(value) -> str:
    """Normalize a user-provided API alias; returns '' when empty.

    Model names are used in URL paths (/v1/models/<id>), so keep the same safe
    character set as generated ids.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text).strip("._-")[:64]


def row_alias(row: dict) -> str:
    """Explicit alias stored on a deployment row, if any."""
    if not isinstance(row, dict):
        return ""
    return sanitize_alias(row.get("alias", ""))


def deployment_names(paths: list[str], aliases: dict[str, str] | None = None) -> dict[str, str]:
    """Unique API ids for all selected models, keeping the first one unchanged when possible.

    aliases maps a model path to an explicit API id. Explicit aliases are assigned
    first and win over folder-derived ids; duplicates still get a numeric suffix.
    """
    aliases = aliases or {}
    paths = list(paths)
    bases = {path: sanitize_alias(aliases.get(path, "")) or served_name_for(path) for path in paths}
    reserved = set(bases.values())
    names: dict[str, str] = {}
    used: set[str] = set()
    # Explicit aliases are reserved first so generated ids step aside for them.
    for path in paths:
        alias = sanitize_alias(aliases.get(path, ""))
        if not alias:
            continue
        name, suffix = alias, 2
        while name in used:
            name = f"{alias}-{suffix}"
            suffix += 1
        names[path] = name
        used.add(name)
    for path in paths:
        if path in names:
            continue
        base = bases[path]
        name, suffix = base, 2
        while name in used or (name != base and name in reserved):
            name = f"{base}-{suffix}"
            suffix += 1
        names[path] = name
        used.add(name)
    return {path: names[path] for path in paths}


def deployment_names_for_rows(rows: list[dict]) -> dict[str, str]:
    """API ids for Settings/deployment rows, honoring explicit per-row aliases."""
    valid = [row for row in rows if isinstance(row, dict) and str(row.get("path", "")).strip()]
    paths = [str(row.get("path", "")).strip("/") for row in valid]
    aliases = {str(row.get("path", "")).strip("/"): row_alias(row) for row in valid}
    return deployment_names(paths, aliases)


def classify_graph(graph_text: str, repo_or_name: str = "") -> str:
    """Detect the served task from a MediaPipe graph generated by OVMS."""
    text = graph_text or ""
    lower_name = (repo_or_name or "").lower()
    if "LLMCalculator" in text:
        if any(marker in lower_name for marker in _VLM_NAME_MARKERS):
            return "vlm"
        return "llm"
    if "EmbeddingsCalculator" in text:
        return "embed"
    if "RerankCalculator" in text:
        return "rerank"
    if "S2tCalculator" in text:
        return "asr"
    if "T2sCalculator" in text:
        return "tts"
    if "ImageGenCalculator" in text:
        return "image"
    return detect_category(repo_or_name)


def task_for_category(key: str) -> str | None:
    return CATEGORIES.get(key, CATEGORIES["other"]).task


@dataclass
class LocalModel:
    rel_path: str
    abs_path: str
    name: str
    size_bytes: int
    category: str
    quant: str
    has_graph: bool
    xml_count: int
    file_count: int
    modified_ts: float
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)

    @property
    def api_base_name(self) -> str:
        return served_name_for(self.rel_path)

    @property
    def task(self) -> str | None:
        return task_for_category(self.category)

    @property
    def category_text(self) -> str:
        return category_label(self.category)

    @property
    def extension(self) -> str:
        if self.has_graph:
            return "MediaPipe graph"
        if self.xml_count:
            return "OpenVINO IR"
        return "Folder"

    def as_dict(self) -> dict:
        return {"rel_path": self.rel_path, "size_bytes": self.size_bytes, "category": self.category,
                "capabilities": self.capabilities.to_dict()}


def _is_model_dir(path: Path) -> bool:
    if (path / "graph.pbtxt").is_file():
        return True
    try:
        names = os.listdir(path)
    except OSError:
        return False
    has_xml = any(name.endswith(".xml") for name in names)
    has_bin = any(name.endswith(".bin") for name in names)
    if has_xml and has_bin:
        return True
    if has_xml and ("config.json" in names or "model_index.json" in names):
        return True
    return False


def _dir_stats(path: Path) -> tuple[int, int, float]:
    total = 0
    count = 0
    modified = 0.0
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for filename in files:
            full = os.path.join(root, filename)
            try:
                st = os.stat(full, follow_symlinks=False)
            except OSError:
                continue
            total += st.st_size
            count += 1
            modified = max(modified, st.st_mtime)
    try:
        modified = max(modified, path.stat().st_mtime)
    except OSError:
        pass
    return total, count, modified


def installed_model_ids(models_dir: str | os.PathLike, max_depth: int = 5) -> set[str]:
    """Lower-case relative paths of model folders already present in the model directory.

    Lightweight alternative to scan_models: never stats model files, only checks for the marker
    files that make a folder servable. Used to mark downloaded rows in the Hugging Face catalog.
    """
    base = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    found: set[str] = set()
    if not base.is_dir():
        return found

    def walk(directory: Path, depth: int) -> None:
        if depth > max_depth:
            return
        if _is_model_dir(directory) and directory != base:
            found.add(os.path.relpath(directory, base).replace(os.sep, "/").lower())
            return
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name.lower())
        except OSError:
            return
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False) or entry.name.startswith("."):
                continue
            if entry.name in {"__pycache__", "node_modules"}:
                continue
            walk(Path(entry.path), depth + 1)

    walk(base, 0)
    return found


def is_model_installed(repo_id: str, installed_ids: set[str] | frozenset[str]) -> bool:
    """True when a Hugging Face repo id already has a folder in the local library.

    Matches either the full ``owner/name`` path (OVMS pull layout) or a top-level folder named
    after the repository (a manually placed model).
    """
    rid = str(repo_id or "").strip().strip("/").lower()
    if not rid:
        return False
    if rid in installed_ids:
        return True
    base = rid.rsplit("/", 1)[-1]
    return base in installed_ids


def scan_models(models_dir: str | os.PathLike, max_depth: int = 5) -> list[LocalModel]:
    """Find servable OpenVINO models (folders or nested org/model layouts) under models_dir."""
    base = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    found: list[LocalModel] = []
    if not base.is_dir():
        return found

    def walk(directory: Path, depth: int) -> None:
        if depth > max_depth:
            return
        if _is_model_dir(directory) and directory != base:
            found.append(_make_local_model(base, directory))
            return
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name.lower())
        except OSError:
            return
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False) or entry.name.startswith("."):
                continue
            if entry.name in {"__pycache__", "node_modules"}:
                continue
            walk(Path(entry.path), depth + 1)

    walk(base, 0)
    found.sort(key=lambda m: m.rel_path.lower())
    return found


def _make_local_model(base: Path, folder: Path) -> LocalModel:
    rel = os.path.relpath(folder, base).replace(os.sep, "/")
    size, count, modified = _dir_stats(folder)
    has_graph = (folder / "graph.pbtxt").is_file()
    try:
        xml_count = sum(1 for name in os.listdir(folder) if name.endswith(".xml"))
    except OSError:
        xml_count = 0
    graph_text = ""
    if has_graph:
        try:
            graph_text = (folder / "graph.pbtxt").read_text(encoding="utf-8", errors="replace")
        except OSError:
            graph_text = ""
    if graph_text:
        category = classify_graph(graph_text, rel)
    else:
        category = detect_category(rel)
    quant, _ = detect_quant(rel)
    has_config = (folder / "config.json").is_file() or (folder / "model_index.json").is_file()
    can_configure = not has_graph and xml_count > 0 and has_config
    capabilities = scan_local_capabilities(folder, rel, category, graph_text=graph_text,
                                           can_configure=can_configure)
    return LocalModel(
        rel_path=rel, abs_path=str(folder), name=folder.name, size_bytes=size, category=category,
        quant=quant or "—", has_graph=has_graph, xml_count=xml_count, file_count=count,
        modified_ts=modified, capabilities=capabilities,
    )


def is_within(base: str | os.PathLike, target: str | os.PathLike) -> bool:
    """True when target resolves inside base (protects deletion / path edit endpoints)."""
    base_real = os.path.realpath(os.path.expanduser(str(base)))
    target_real = os.path.realpath(os.path.expanduser(str(target)))
    try:
        return os.path.commonpath([base_real, target_real]) == base_real
    except ValueError:
        return False


def remove_model_dir(models_dir: str | os.PathLike, target: str | os.PathLike) -> tuple[bool, str]:
    """Delete a model folder. Returns (ok, error message)."""
    base = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    folder = Path(os.path.abspath(os.path.expanduser(str(target))))
    if folder == base or not is_within(base, folder):
        return False, "Refusing to delete a folder outside the model library."
    if not folder.exists():
        return True, ""
    try:
        shutil.rmtree(folder)
        # Clean up an empty organisation folder such as OpenVINO/.
        parent = folder.parent
        if parent != base and is_within(base, parent):
            try:
                parent.rmdir()
            except OSError:
                pass
        return True, ""
    except OSError as exc:
        return False, str(exc)


def remove_model_dir_as_root(models_dir: str | os.PathLike, target: str | os.PathLike, runtime, image: str) -> tuple[bool, str]:
    """Fallback for folders created by a different uid: delete through a short-lived container."""
    base = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    folder = Path(os.path.abspath(os.path.expanduser(str(target))))
    if folder == base or not is_within(base, folder):
        return False, "Refusing to delete a folder outside the model library."
    rel = os.path.relpath(folder, base).replace(os.sep, "/")
    cmd = runtime.base_cmd() + [
        "run", "--rm", "--user", "0:0", "--entrypoint", "/bin/rm",
        "-v", f"{base}:/models:z", image, "-rf", f"/models/{rel}",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, proc.stdout.strip()[-400:]
    return True, ""


def detect_task_from_model_dir(folder: Path) -> str | None:
    """Pick a sensible --pull task when adopting an existing folder as a custom repo entry."""
    graph = folder / "graph.pbtxt"
    if graph.is_file():
        try:
            return task_for_category(classify_graph(graph.read_text(encoding="utf-8", errors="replace"), folder.name))
        except OSError:
            pass
    return task_for_category(detect_category(folder.name))
