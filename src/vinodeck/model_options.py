"""Per-model OpenVINO generation options: speculative decoding, KV cache, parsers and MoE offload.

Options are stored on a server deployment row under the ``options`` key (only non-default
values are serialised) and turned into MediaPipe ``LLMCalculatorOptions`` by the deployment
builder (or passed as OVMS ``--configure`` / graph fields).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

SPEC_MODES = ("off", "mtp", "draft")
DRAFT_DEVICES = ("", "CPU", "GPU", "NPU")
KV_CACHE_PRECISIONS = ("", "u8", "u4")
PIPELINE_TYPES = ("", "LM", "LM_CB", "VLM", "VLM_CB", "OMNI")

REASONING_PARSERS = ("", "none", "qwen3", "gemma4", "gptoss", "onyx", "minicpm5", "lfm2", "devstral")
TOOL_PARSERS = ("", "none", "llama3", "hermes3", "phi4", "mistral", "gptoss", "qwen3coder", "devstral",
                "lfm2", "gemma4", "onyx", "minicpm5")

MTP_HEAD_FILE = "openvino_mtp_model.xml"
# OVMS defaults max_num_batched_tokens to 256, which rejects normal agent prompts
# (coding agents routinely send 10k+ tokens). Use a larger default when left on auto.
DEFAULT_MAX_NUM_BATCHED_TOKENS = 32768
BATCHED_TOKEN_PRESETS = tuple(8192 * i for i in range(1, 11))
# Keep the validation cap independent from the UI presets so larger saved values are preserved.
MAX_NUM_BATCHED_TOKENS = 327680

DEFAULT_MODEL_OPTIONS: dict[str, Any] = {
    "spec_mode": "off",            # off | mtp | draft
    "draft_path": "",              # relative folder inside models_dir (for draft mode)
    "draft_device": "",            # "" inherits the main model device
    "kv_cache_precision": "",      # "" | u8 | u4
    "prefix_caching": True,
    "dynamic_split_fuse": True,
    "max_num_seqs": 0,             # 0 = OVMS default (256)
    "max_num_batched_tokens": DEFAULT_MAX_NUM_BATCHED_TOKENS,
    "cache_size": 0,               # GB, 0 = dynamic allocation
    "reasoning_parser": "",        # "" auto-detect, "none" disables
    "tool_parser": "",             # "" auto-detect, "none" disables
    "tool_guided_generation": False,
    "offload_moe_ratio": "",       # "" or a percentage string 0..100
    "pipeline_type": "",           # "" auto, LM, LM_CB, VLM, VLM_CB, OMNI
}


def _as_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off", ""):
            return False
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_percent(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().rstrip("%").strip()
    if not text:
        return ""
    try:
        number = float(text)
    except ValueError:
        return ""
    if number < 0 or number > 100:
        return ""
    if number == int(number):
        return str(int(number))
    return f"{number:g}"


def normalize_model_options(raw: Any) -> dict[str, Any]:
    """Return a full, sanitised options dictionary (all keys present)."""
    source = raw if isinstance(raw, dict) else {}
    options = dict(DEFAULT_MODEL_OPTIONS)

    spec_mode = str(source.get("spec_mode", "off") or "off").strip().lower()
    options["spec_mode"] = spec_mode if spec_mode in SPEC_MODES else "off"
    options["draft_path"] = str(source.get("draft_path", "") or "").strip().strip("/")
    draft_device = str(source.get("draft_device", "") or "").strip().upper()
    options["draft_device"] = draft_device if draft_device in DRAFT_DEVICES else ""
    if options["spec_mode"] == "off":
        options["draft_path"] = ""
        options["draft_device"] = ""
    elif options["spec_mode"] == "mtp":
        options["draft_path"] = ""

    precision = str(source.get("kv_cache_precision", "") or "").strip().lower()
    options["kv_cache_precision"] = precision if precision in KV_CACHE_PRECISIONS else ""

    options["prefix_caching"] = _as_bool(source.get("prefix_caching", True), True)
    options["dynamic_split_fuse"] = _as_bool(source.get("dynamic_split_fuse", True), True)
    options["max_num_seqs"] = _as_int(source.get("max_num_seqs", 0), 0, 0, 4096)
    batched = _as_int(source.get("max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS),
                      DEFAULT_MAX_NUM_BATCHED_TOKENS, 0, MAX_NUM_BATCHED_TOKENS)
    options["max_num_batched_tokens"] = batched or DEFAULT_MAX_NUM_BATCHED_TOKENS
    options["cache_size"] = _as_int(source.get("cache_size", 0), 0, 0, 1024)

    options["reasoning_parser"] = str(source.get("reasoning_parser", "") or "").strip().lower()
    options["tool_parser"] = str(source.get("tool_parser", "") or "").strip().lower()
    options["tool_guided_generation"] = _as_bool(source.get("tool_guided_generation", False), False)
    options["offload_moe_ratio"] = _as_percent(source.get("offload_moe_ratio", ""))

    pipeline = str(source.get("pipeline_type", "") or "").strip().upper()
    options["pipeline_type"] = pipeline if pipeline in PIPELINE_TYPES else ""
    return options


def compact_model_options(raw: Any) -> dict[str, Any]:
    """Keep only values that differ from defaults (what gets persisted in state/manifest)."""
    normalized = normalize_model_options(raw)
    return {key: value for key, value in normalized.items() if DEFAULT_MODEL_OPTIONS[key] != value}


def row_options(row: dict) -> dict[str, Any]:
    """Full options for a deployment row."""
    return normalize_model_options(row.get("options") if isinstance(row, dict) else None)


def set_row_options(row: dict, raw: Any) -> None:
    """Store compact options on a row, dropping the key when everything is default."""
    compact = compact_model_options(raw)
    if compact:
        row["options"] = compact
    else:
        row.pop("options", None)


def is_default(options: Any) -> bool:
    return not compact_model_options(options)


def has_mtp_head(models_dir: str | Path, rel_path: str) -> bool:
    return (Path(models_dir) / rel_path / MTP_HEAD_FILE).is_file()


def draft_folder_ready(folder: str | Path) -> bool:
    target = Path(folder)
    return target.is_dir() and ((target / "openvino_model.xml").is_file()
                                or (target / MTP_HEAD_FILE).is_file())


def options_summary(raw: Any) -> str:
    """Short human-readable summary for the deployment row (English source string, translated by caller)."""
    from .i18n import tr

    options = normalize_model_options(raw)
    parts: list[str] = []
    if options["spec_mode"] == "mtp":
        parts.append("MTP")
    elif options["spec_mode"] == "draft":
        name = options["draft_path"].rsplit("/", 1)[-1] or "draft"
        parts.append(tr("Draft: {name}").format(name=name))
    if options["kv_cache_precision"]:
        parts.append(tr("KV {precision}").format(precision=options["kv_cache_precision"]))
    if not options["prefix_caching"]:
        parts.append(tr("no prefix cache"))
    if not options["dynamic_split_fuse"]:
        parts.append(tr("no split-fuse"))
    if options["tool_guided_generation"]:
        parts.append(tr("guided tools"))
    if options["offload_moe_ratio"]:
        parts.append(tr("MoE offload {ratio}%").format(ratio=options["offload_moe_ratio"]))
    if options["reasoning_parser"] and options["reasoning_parser"] != "none":
        parts.append(tr("reasoning: {parser}").format(parser=options["reasoning_parser"]))
    if options["tool_parser"] and options["tool_parser"] != "none":
        parts.append(tr("tools: {parser}").format(parser=options["tool_parser"]))
    if options["draft_device"]:
        parts.append(tr("draft on {device}").format(device=options["draft_device"]))
    if options["pipeline_type"]:
        parts.append(options["pipeline_type"])
    if options["max_num_seqs"]:
        parts.append(tr("seqs {n}").format(n=options["max_num_seqs"]))
    if options["cache_size"]:
        parts.append(tr("KV cache {n} GB").format(n=options["cache_size"]))
    return " · ".join(parts)
