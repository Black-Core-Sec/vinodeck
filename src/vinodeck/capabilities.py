"""Model capability detection: MTP / draft strategy, vision, reasoning, tools and context length.

Exact capabilities come from files in the model folder (the same markers OVMS uses to pick a
speculative decoding strategy). Reasoning, tool calling and context length are best-effort
heuristics based on the model name, Hugging Face tags, config.json and the chat template.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .i18n import tr

MTP_HEAD_FILE = "openvino_mtp_model.xml"
DRAFT_STRATEGIES = ("", "mtp", "dflash", "eagle3", "fast_draft")

_TAIL_BYTES = 256 * 1024
_MAX_LINES = 500

_REASONING_NAME_MARKERS = (
    "qwen3", "qwq", "deepseek-r1", "gpt-oss", "gemma-4", "magistral", "glm-4", "glm4",
    "ernie-4", "phi-4-reasoning", "minicpm5", "lfm2", "devstral", "onyx", "thinking",
)
_TOOL_NAME_MARKERS = (
    "qwen3", "qwen2.5", "qwen2", "llama-3.1", "llama-3.2", "llama-3.3", "llama-4", "mistral",
    "mixtral", "hermes", "phi-4", "phi4", "gemma-3", "gemma-4", "gpt-oss", "deepseek", "devstral",
    "minicpm", "glm-4", "glm4", "command-r",
)
_REASONING_TAGS = {"reasoning", "reasoning-model", "thinking", "thinking-model", "chain-of-thought"}
_TOOL_TAGS = {"tool-calling", "function-calling", "tool-use", "tools", "agent"}

_REASONING_TEMPLATE_MARKERS = ("<think", "</think", "<|channel|>analysis", "<|channel|>thought",
                               "reasoning_content")
_TOOL_TEMPLATE_MARKERS = ("tool_call", "tool_calls", "<|tool_call|>", "<tools>", "tool_use",
                          '"tools"', "'tools'")

_DFLASH_RE = re.compile(r"dflash|d-flash", re.IGNORECASE)
_EAGLE3_RE = re.compile(r"eagle[-_]?3", re.IGNORECASE)
_FAST_DRAFT_RE = re.compile(r"fast[-_ ]?draft|(?:^|[-_/ ])draft(?:$|[-_/ ])", re.IGNORECASE)


@dataclass
class ModelCapabilities:
    """Capabilities known for one model (serialisable for manifests and the catalog cache)."""

    mtp: bool = False
    draft: str = ""          # "", "mtp", "dflash", "eagle3", "fast_draft"
    llm: bool = False        # OpenVINO generation options (LLM/VLM calculator or configured pipeline)
    vision: bool = False
    reasoning: bool = False
    tools: bool = False
    context_length: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Any) -> "ModelCapabilities":
        if not isinstance(raw, dict):
            return cls()
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        data: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in known:
                continue
            if key in ("mtp", "llm", "vision", "reasoning", "tools"):
                data[key] = bool(value)
            elif key == "draft":
                text = str(value or "").strip().lower()
                data[key] = text if text in DRAFT_STRATEGIES else ""
            elif key == "context_length":
                try:
                    data[key] = max(0, int(value))
                except (TypeError, ValueError):
                    data[key] = 0
        return cls(**data)

    def has_badges(self) -> bool:
        return bool(self.mtp or self.draft or self.vision or self.reasoning or self.tools or self.context_length)


def _load_json_object(path: Path) -> dict | None:
    try:
        if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
            return None
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _read_template(folder: Path) -> str:
    """Concatenate chat template snippets from tokenizer_config.json and jinja files (bounded)."""
    chunks: list[str] = []
    tokenizer = _load_json_object(folder / "tokenizer_config.json")
    if tokenizer:
        value = tokenizer.get("chat_template")
        if isinstance(value, str):
            chunks.append(value[:100_000])
        elif isinstance(value, list):
            chunks.extend(str(item.get("template", ""))[:50_000] for item in value if isinstance(item, dict))
    for name in ("chat_template.jinja", "chat_template.txt"):
        path = folder / name
        try:
            if path.is_file() and path.stat().st_size <= 1024 * 1024:
                chunks.append(path.read_text(encoding="utf-8", errors="replace")[:100_000])
        except OSError:
            continue
    return "\n".join(chunks)


def extract_context_length(config: dict | None) -> int:
    """Find the context window in config.json (including nested text/llm configs)."""
    if not isinstance(config, dict):
        return 0
    candidates = [config]
    for nested in ("text_config", "llm_config", "language_config", "decoder"):
        value = config.get(nested)
        if isinstance(value, dict):
            candidates.append(value)
    for source in candidates:
        for key in ("max_position_embeddings", "max_sequence_length", "seq_length", "n_positions", "n_ctx",
                    "max_context_length"):
            try:
                number = int(source.get(key) or 0)
            except (TypeError, ValueError):
                continue
            if number > 0:
                return number
    return 0


def _config_has_vision(config: dict | None) -> bool:
    if not isinstance(config, dict):
        return False
    if isinstance(config.get("vision_config"), dict):
        return True
    model_type = str(config.get("model_type") or "").lower()
    return model_type in {"gemma3", "gemma4", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "llava", "idefics2",
                          "idefics3", "paligemma", "internvl", "minicpmv", "phi3_v", "phi4mm"}


def _names_blob(name: str, config: dict | None) -> str:
    parts = [str(name or "").lower()]
    if isinstance(config, dict):
        for key in ("architectures", "model_type"):
            value = config.get(key)
            if isinstance(value, list):
                parts.extend(str(item).lower() for item in value)
            elif value:
                parts.append(str(value).lower())
    return " ".join(parts)


def heuristic_capabilities(name: str, tags: list[str] | tuple[str, ...] = (), config: dict | None = None,
                           template: str = "") -> dict[str, Any]:
    """Best-effort reasoning / tools / context / vision hints from metadata (never guaranteed)."""
    tag_set = {str(t).strip().lower() for t in (tags or ())}
    blob = _names_blob(name, config)
    template_low = (template or "").lower()
    reasoning = (
        bool(tag_set & _REASONING_TAGS)
        or any(marker in blob for marker in _REASONING_NAME_MARKERS)
        or any(marker in template_low for marker in _REASONING_TEMPLATE_MARKERS)
    )
    tools = (
        bool(tag_set & _TOOL_TAGS)
        or any(marker in blob for marker in _TOOL_NAME_MARKERS)
        or any(marker in template_low for marker in _TOOL_TEMPLATE_MARKERS)
    )
    return {
        "reasoning": reasoning,
        "tools": tools,
        "context_length": extract_context_length(config),
        "vision": _config_has_vision(config),
    }


def draft_strategy_from_name(name: str, tags: list[str] | tuple[str, ...] = ()) -> str:
    """Guess a draft strategy from the repository/folder name or tags."""
    blob = " ".join([str(name or "")] + [str(t) for t in (tags or ())]).lower()
    if _DFLASH_RE.search(blob):
        return "dflash"
    if _EAGLE3_RE.search(blob):
        return "eagle3"
    if _FAST_DRAFT_RE.search(blob):
        return "fast_draft"
    return ""


def _line_is_truthy(line: str, key: str) -> bool:
    pos = line.find(key)
    if pos < 0:
        return False
    value_pos = line.find("value=", pos)
    if value_pos < 0:
        return False
    rest = line[value_pos:]
    return '"1"' in rest or '"True"' in rest or '"true"' in rest


def rt_info_strategy(xml_path: str | Path) -> str:
    """Read the OpenVINO IR ``<rt_info>`` block from the tail and detect DFlash / EAGLE3 markers.

    Mirrors OVMS ``detectDraftModelStrategy``: walks lines from the end upward until the opening
    ``<rt_info`` tag, looking for ``dflash_mode`` / ``eagle3_mode`` set to 1/true. DFlash wins.
    """
    path = Path(xml_path)
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            start = max(0, size - _TAIL_BYTES)
            handle.seek(start)
            tail = handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""
    lines = tail.splitlines()
    if start > 0 and lines:
        lines = lines[1:]  # the first line is likely cut in the middle
    in_rt_info = False
    found_dflash = False
    found_eagle3 = False
    for line in reversed(lines[-_MAX_LINES:]):
        if "</rt_info>" in line:
            in_rt_info = True
            continue
        if "<rt_info" in line:
            break
        if not in_rt_info:
            continue
        if _line_is_truthy(line, "dflash_mode"):
            found_dflash = True
        if _line_is_truthy(line, "eagle3_mode"):
            found_eagle3 = True
    if found_dflash:
        return "dflash"
    if found_eagle3:
        return "eagle3"
    return ""


def detect_draft_strategy(folder: str | Path) -> str:
    """Strategy OVMS would use if this folder is selected as ``draft_models_path``.

    Returns "mtp", "dflash", "eagle3", "fast_draft" or "" when the folder has no draft IR.
    """
    target = Path(folder)
    if (target / MTP_HEAD_FILE).is_file():
        return "mtp"
    xml = target / "openvino_model.xml"
    if not xml.is_file():
        return ""
    explicit = rt_info_strategy(xml)
    if explicit:
        return explicit
    return "fast_draft"


def scan_local_capabilities(folder: str | Path, rel_path: str, category: str, graph_text: str = "",
                            can_configure: bool = False) -> ModelCapabilities:
    """Detect capabilities for a local model folder."""
    target = Path(folder)
    mtp = (target / MTP_HEAD_FILE).is_file()
    draft = ""
    if mtp:
        draft = "mtp"
    elif (target / "openvino_model.xml").is_file():
        explicit = rt_info_strategy(target / "openvino_model.xml")
        if explicit:
            draft = explicit
        elif draft_strategy_from_name(rel_path) == "fast_draft":
            # OVMS treats a plain openvino_model.xml selected as draft as Fast Draft. Only label a
            # library model as Fast Draft when its name says so (a regular model is not a draft).
            draft = "fast_draft"
    config = _load_json_object(target / "config.json")
    template = _read_template(target)
    heuristic = heuristic_capabilities(rel_path, tags=(), config=config, template=template)
    llm = category in ("llm", "vlm") and ("LLMCalculator" in (graph_text or "") or bool(can_configure))
    return ModelCapabilities(
        mtp=mtp, draft=draft, llm=llm,
        vision=category == "vlm" or bool(heuristic["vision"]),
        reasoning=bool(heuristic["reasoning"]), tools=bool(heuristic["tools"]),
        context_length=int(heuristic["context_length"]),
    )


def catalog_capabilities(repo_id: str, category: str, tags: list[str] | tuple[str, ...] = (),
                         config: dict | None = None, mtp: bool = False) -> ModelCapabilities:
    """Capabilities for a Hugging Face catalog entry (metadata only, before download)."""
    heuristic = heuristic_capabilities(repo_id, tags=tags, config=config, template="")
    return ModelCapabilities(
        mtp=bool(mtp), draft=draft_strategy_from_name(repo_id, tags),
        llm=category in ("llm", "vlm"),
        vision=category == "vlm" or bool(heuristic["vision"]),
        reasoning=bool(heuristic["reasoning"]), tools=bool(heuristic["tools"]),
        context_length=int(heuristic["context_length"]),
    )


def capability_badges(caps: ModelCapabilities | dict | None, *, include_context: bool = True
                      ) -> list[tuple[str, str, str]]:
    """Return [(label, tone, tooltip)] for a model's capabilities."""
    if not isinstance(caps, ModelCapabilities):
        caps = ModelCapabilities.from_dict(caps)
    badges: list[tuple[str, str, str]] = []
    if caps.mtp or caps.draft == "mtp":
        badges.append((tr("MTP"), "teal",
                       tr("MTP head found in the model folder (openvino_mtp_model.xml)")))
    if caps.draft == "dflash":
        badges.append((tr("DFlash"), "violet",
                       tr("Draft model strategy detected from the OpenVINO IR metadata: DFlash")))
    elif caps.draft == "eagle3":
        badges.append((tr("EAGLE3"), "blue",
                       tr("Draft model strategy detected from the OpenVINO IR metadata: EAGLE3")))
    elif caps.draft == "fast_draft":
        badges.append((tr("Fast Draft"), "amber",
                       tr("Draft model for Fast Draft speculative decoding (small language model)")))
    if caps.vision:
        badges.append((tr("Vision"), "blue", tr("Vision-language model that accepts image input")))
    if caps.reasoning:
        badges.append((tr("Reasoning"), "violet",
                       tr("Estimated from model metadata: supports reasoning / thinking output")))
    if caps.tools:
        badges.append((tr("Tools"), "amber",
                       tr("Estimated from model metadata: supports tool calling")))
    if include_context and caps.context_length > 0:
        if caps.context_length >= 1024:
            label = tr("Context {n}K").format(n=f"{caps.context_length / 1024:g}")
        else:
            label = tr("Context {n}").format(n=caps.context_length)
        badges.append((label, "muted", tr("Context length from config.json")))
    return badges


def capability_text(caps: ModelCapabilities | dict | None, *, include_context: bool = True) -> str:
    return " · ".join(label for label, _tone, _tip in capability_badges(caps, include_context=include_context))


def capabilities_from_files(names: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Hints from repository file names (Hugging Face siblings): MTP head and draft markers."""
    result: dict[str, Any] = {}
    basenames = [str(name or "").replace("\\", "/").rsplit("/", 1)[-1] for name in (names or [])]
    if MTP_HEAD_FILE in basenames:
        result["mtp"] = True
    draft = draft_strategy_from_name(" ".join(basenames))
    if draft and draft != "fast_draft":
        result["draft"] = draft
    return result
