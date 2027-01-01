"""Turn selected local models into an OVMS deployment (config.json + patched graphs)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .i18n import tr
from .model_options import (DEFAULT_MAX_NUM_BATCHED_TOKENS, MTP_HEAD_FILE, compact_model_options,
                            normalize_model_options, row_options)
from .models import (CATEGORIES, classify_graph, deployment_names_for_rows, detect_category, is_within, row_alias,
                     scan_models, task_for_category)
from .util import command_preview

MODE_TO_DEVICE = {"CPU": "CPU", "GPU": "GPU", "NPU": "NPU", "MULTI": "MULTI:GPU,CPU"}

# MediaPipe calculator options that select an OpenVINO device and the field they use.
GRAPH_DEVICES = {
    "mediapipe.LLMCalculatorOptions": "device",
    "mediapipe.ImageGenCalculatorOptions": "device",
    "mediapipe.EmbeddingsCalculatorOVOptions": "target_device",
    "mediapipe.RerankCalculatorOVOptions": "target_device",
    "mediapipe.S2tCalculatorOptions": "target_device",
    "mediapipe.T2sCalculatorOptions": "target_device",
}

_TOKEN_RE = re.compile(
    r"""\#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[A-Za-z_][A-Za-z0-9_.]*|[^\s]"""
)


class DeploymentError(RuntimeError):
    """Raised when a deployment cannot be generated; message is user-facing."""


@dataclass
class DeploymentEntry:
    path: str
    name: str
    mode: str
    device: str
    category: str
    source_kind: str  # graph | configured | ir
    options: dict = field(default_factory=dict)
    alias: str = ""  # explicit API alias; empty means derived from the folder name

    @property
    def task(self) -> str | None:
        return task_for_category(self.category)


@dataclass
class DeploymentInfo:
    entries: list[DeploymentEntry] = field(default_factory=list)
    models_dir: str = ""
    deploy_dir: str = ""
    port: int = 0
    localhost_only: bool = True

    @property
    def names(self) -> list[str]:
        return [entry.name for entry in self.entries]

    @property
    def chat_names(self) -> list[str]:
        return [entry.name for entry in self.entries if entry.category in ("llm", "vlm")]

    @property
    def embed_names(self) -> list[str]:
        return [entry.name for entry in self.entries if entry.category == "embed"]

    def entry_for(self, name: str) -> DeploymentEntry | None:
        return next((entry for entry in self.entries if entry.name == name), None)

    def to_dict(self) -> dict:
        return {
            "entries": [asdict(entry) for entry in self.entries],
            "models_dir": self.models_dir,
            "deploy_dir": self.deploy_dir,
            "port": self.port,
            "localhost_only": self.localhost_only,
        }

    @classmethod
    def from_dict(cls, raw: dict | None) -> "DeploymentInfo | None":
        if not isinstance(raw, dict):
            return None
        try:
            entries = [DeploymentEntry(**item) for item in raw.get("entries", [])]
        except TypeError:
            return None
        return cls(entries=entries, models_dir=raw.get("models_dir", ""), deploy_dir=raw.get("deploy_dir", ""),
                   port=int(raw.get("port", 0) or 0), localhost_only=bool(raw.get("localhost_only", True)))


def _option_blocks(tokens: list[tuple[int, int, str]], words: list[str]):
    """Yield (option_name, field, option_token_index) for every known calculator options block."""
    for i, word in enumerate(words):
        if word not in GRAPH_DEVICES:
            continue
        # Expect: [ type.googleapis.com / mediapipe.X ] : { ... }
        j = i + 1
        if j + 2 >= len(words) or words[j] != "]" or words[j + 1] != ":" or words[j + 2] not in ("{", "<"):
            continue
        yield word, GRAPH_DEVICES[word], j + 2


def graph_with_device(graph: str, device: str) -> tuple[str, int]:
    """Return (graph with the OpenVINO device set in every known calculator, blocks patched).

    Handles both graphs that already contain `device`/`target_device` and graphs
    where the field is omitted (OVMS then uses its own default, usually CPU).
    """
    matches = [m for m in _TOKEN_RE.finditer(graph) if not m.group(0).startswith("#")]
    tokens = [(m.start(), m.end(), m.group(0)) for m in matches]
    words = [t[2] for t in tokens]
    edits: list[tuple[int, int, str]] = []
    patched_blocks = 0
    handled_openers: set[int] = set()
    for option_name, field_name, open_idx in _option_blocks(tokens, words):
        if open_idx in handled_openers or open_idx >= len(tokens):
            continue
        handled_openers.add(open_idx)
        opener = words[open_idx]
        closer = "}" if opener == "{" else ">"
        depth = 1
        found = False
        j = open_idx + 1
        while j < len(tokens):
            word = words[j]
            if word in ("{", "<"):
                depth += 1
            elif word in ("}", ">"):
                depth -= 1
                if depth == 0:
                    break
            elif depth == 1 and word == field_name and j + 2 < len(tokens) and words[j + 1] == ":":
                value_idx = j + 2
                value_word = words[value_idx]
                if value_word not in ("{", "<", "}", ">"):
                    start, end, _ = tokens[value_idx]
                    replacement = f'"{device}"'
                    if start < end:
                        edits.append((start, end, replacement))
                        found = True
                    break
            j += 1
        if not found:
            insert_at = tokens[open_idx][1]
            edits.append((insert_at, insert_at, f'\n  {field_name}: "{device}"\n'))
        patched_blocks += 1
    result = graph
    for start, end, replacement in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        result = result[:start] + replacement + result[end:]
    return result, patched_blocks


def patch_subconfig(raw: dict | str, device: str, container_base: str) -> tuple[dict, str]:
    """Clone an OVMS subconfig and point its models at the selected device and container path."""
    data = json.loads(raw) if isinstance(raw, str) else json.loads(json.dumps(raw))
    for item in data.get("model_config_list", []):
        config = item.get("config")
        if not isinstance(config, dict):
            continue
        config["target_device"] = device
        relative = config.get("base_path") or config.get("name", "")
        config["base_path"] = f"{container_base.rstrip('/')}/{relative.lstrip('/')}"
    return data, json.dumps(data, indent=2)


def _format_llm_value(field: str, value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if field == "pipeline_type":
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _unquote_graph_string(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        body = raw[1:-1]
        if raw[0] == '"':
            try:
                return json.loads(raw)
            except ValueError:
                return body
        return body.replace("\\'", "'").replace('\\"', '"')
    return raw


def patch_llm_options(graph: str, fields: dict | None = None,
                      plugin_config: dict | None = None) -> tuple[str, int]:
    """Set top-level fields inside every mediapipe.LLMCalculatorOptions block.

    fields: {field_name: value} — strings become quoted protobuf strings (except pipeline_type,
    which is an enum), bools/ints stay bare. plugin_config is merged with the existing JSON
    plugin config (KV_CACHE_PRECISION and friends). Missing fields are inserted before the
    closing brace. Returns (patched_graph, number_of_llm_blocks).
    """
    fields = dict(fields or {})
    matches = [m for m in _TOKEN_RE.finditer(graph) if not m.group(0).startswith("#")]
    tokens = [(m.start(), m.end(), m.group(0)) for m in matches]
    words = [t[2] for t in tokens]
    blocks = list(_option_blocks(tokens, words))
    llm_blocks = [(option_name, open_idx) for option_name, _field, open_idx in blocks
                  if option_name == "mediapipe.LLMCalculatorOptions" and open_idx < len(tokens)]
    edits: list[tuple[int, int, str]] = []
    for _option_name, open_idx in llm_blocks:
        # find the matching closing brace of this options block
        depth = 1
        closer_idx = open_idx + 1
        while closer_idx < len(tokens) and depth:
            word = words[closer_idx]
            if word in ("{", "<"):
                depth += 1
            elif word in ("}", ">"):
                depth -= 1
            if depth == 0:
                break
            closer_idx += 1
        if closer_idx >= len(tokens):
            continue
        found: dict[str, tuple[int, int, str, int]] = {}
        j = open_idx + 1
        nested = 1
        while j < closer_idx:
            word = words[j]
            if word in ("{", "<"):
                nested += 1
                j += 1
                continue
            if word in ("}", ">"):
                nested -= 1
                j += 1
                continue
            if nested == 1 and j + 1 < closer_idx and words[j + 1] == ":":
                value_idx = j + 2
                if value_idx < closer_idx and words[value_idx] in ("{", "<"):
                    inner = 1
                    k = value_idx + 1
                    while k < closer_idx and inner:
                        if words[k] in ("{", "<"):
                            inner += 1
                        elif words[k] in ("}", ">"):
                            inner -= 1
                        k += 1
                    end_idx = max(value_idx, k - 1)
                    found[word] = (tokens[value_idx][0], tokens[end_idx][1], tokens[value_idx][2], value_idx)
                    j = end_idx + 1
                elif value_idx < closer_idx:
                    # Bare values such as numbers are split into single-character tokens by _TOKEN_RE,
                    # so consume everything up to the comma / closing brace / next "field:".
                    end_idx = value_idx
                    while end_idx + 1 < closer_idx:
                        nxt = words[end_idx + 1]
                        if nxt in (",", "}", ">", ";"):
                            break
                        if end_idx + 2 < closer_idx and words[end_idx + 2] == ":" and nxt not in ("-", "+"):
                            break
                        end_idx += 1
                    start, stop = tokens[value_idx][0], tokens[end_idx][1]
                    found[word] = (start, stop, graph[start:stop], value_idx)
                    j = end_idx + 1
                continue
            j += 1
        inserted: list[str] = []
        for name, value in fields.items():
            formatted = _format_llm_value(name, value)
            if name in found:
                start, end, _raw, _idx = found[name]
                edits.append((start, end, formatted))
            else:
                inserted.append(f"\n            {name}: {formatted},")
        if plugin_config:
            existing: dict = {}
            if "plugin_config" in found:
                start, end, raw, _idx = found["plugin_config"]
                text = _unquote_graph_string(raw)
                try:
                    parsed = json.loads(text) if text.strip() else {}
                    if isinstance(parsed, dict):
                        existing = parsed
                except ValueError:
                    existing = {}
                existing.update(plugin_config)
                merged = "'" + json.dumps(existing, separators=(",", ":"), ensure_ascii=False) + "'"
                edits.append((start, end, merged))
            else:
                merged = "'" + json.dumps(dict(plugin_config), separators=(",", ":"), ensure_ascii=False) + "'"
                inserted.append(f"\n            plugin_config: {merged},")
        if inserted:
            pos = tokens[closer_idx][0]
            edits.append((pos, pos, "".join(inserted)))
    result = graph
    for start, end, replacement in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        result = result[:start] + replacement + result[end:]
    return result, len(llm_blocks)


def llm_fields_from_options(options: dict, rel_path: str) -> tuple[dict, dict]:
    """Translate per-model options into LLMCalculatorOptions fields and plugin_config updates."""
    compact = compact_model_options(options)
    fields: dict = {}
    plugins: dict = {}
    if "prefix_caching" in compact:
        fields["enable_prefix_caching"] = bool(compact["prefix_caching"])
    if "dynamic_split_fuse" in compact:
        fields["dynamic_split_fuse"] = bool(compact["dynamic_split_fuse"])
    if "max_num_seqs" in compact:
        fields["max_num_seqs"] = int(compact["max_num_seqs"])
    batched = int(compact.get("max_num_batched_tokens") or 0)
    fields["max_num_batched_tokens"] = batched if batched > 0 else DEFAULT_MAX_NUM_BATCHED_TOKENS
    if "cache_size" in compact:
        fields["cache_size"] = int(compact["cache_size"])
    if "reasoning_parser" in compact:
        fields["reasoning_parser"] = compact["reasoning_parser"]
    if "tool_parser" in compact:
        fields["tool_parser"] = compact["tool_parser"]
    if "tool_guided_generation" in compact:
        fields["enable_tool_guided_generation"] = bool(compact["tool_guided_generation"])
    if "offload_moe_ratio" in compact:
        fields["offload_moe_ratio"] = str(compact["offload_moe_ratio"])
    if "pipeline_type" in compact:
        fields["pipeline_type"] = compact["pipeline_type"]
    if "kv_cache_precision" in compact:
        plugins["KV_CACHE_PRECISION"] = compact["kv_cache_precision"]
    if options["spec_mode"] == "mtp":
        fields["draft_models_path"] = f"/models/{rel_path}"
        if options["draft_device"]:
            fields["draft_device"] = options["draft_device"]
    elif options["spec_mode"] == "draft":
        fields["draft_models_path"] = f"/models/{options['draft_path']}"
        if options["draft_device"]:
            fields["draft_device"] = options["draft_device"]
    return fields, plugins


def validate_model_options(options: dict, base: Path, rel_path: str) -> None:
    """Raise DeploymentError when speculative decoding options cannot work for this model."""
    mode = options["spec_mode"]
    if mode == "mtp":
        if not (base / rel_path / MTP_HEAD_FILE).is_file():
            raise DeploymentError(tr("MTP is not available for {model}: openvino_mtp_model.xml was not found "
                                     "in its folder.").format(model=rel_path))
    elif mode == "draft":
        draft = options["draft_path"]
        if not draft:
            raise DeploymentError(tr("Choose a draft model folder for {model}.").format(model=rel_path))
        if draft == rel_path:
            raise DeploymentError(tr("The draft model must be a separate folder from {model}. Use MTP for a "
                                     "built-in prediction head.").format(model=rel_path))
        folder = base / draft
        if not is_within(base, folder) or not folder.is_dir():
            raise DeploymentError(tr("Draft model folder not found: {path}").format(path=draft))
        if not ((folder / "openvino_model.xml").is_file() or (folder / MTP_HEAD_FILE).is_file()):
            raise DeploymentError(tr("The draft model folder {path} has no openvino_model.xml.").format(path=draft))


def _relax_permissions(path: Path) -> None:
    """Make deployment artefacts readable by the container user without following symlinks."""
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass
    for root, dirs, files in os.walk(path):
        for name in dirs:
            full = os.path.join(root, name)
            if not os.path.islink(full):
                try:
                    os.chmod(full, 0o755)
                except OSError:
                    pass
        for name in files:
            full = os.path.join(root, name)
            if not os.path.islink(full):
                try:
                    os.chmod(full, 0o644)
                except OSError:
                    pass


def manifest_path(deploy_dir: str | os.PathLike) -> Path:
    return Path(deploy_dir) / "manifest.json"


def load_manifest(deploy_dir: str | os.PathLike) -> DeploymentInfo | None:
    try:
        raw = json.loads(manifest_path(deploy_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return DeploymentInfo.from_dict(raw)


def save_manifest(info: DeploymentInfo) -> None:
    """Persist the manifest next to config.json (used after OVMS acknowledged the deployment)."""
    target = manifest_path(info.deploy_dir)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(info.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def build_deployment(rows: list[dict], models_dir: str | os.PathLike, deploy_dir: str | os.PathLike,
                     runtime, image: str, log=None) -> DeploymentInfo:
    """Generate a private deployment directory for the selected rows.

    rows: [{"path": "OpenVINO/Qwen3-..", "mode": "CPU"}, ...]
    """
    base = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    target = Path(os.path.abspath(os.path.expanduser(str(deploy_dir))))
    log = log or (lambda *_: None)
    if runtime is None or not runtime.installed():
        raise DeploymentError(tr("Docker was not found. Install Docker and try again."))

    valid_rows: list[dict] = []
    for row in rows:
        rel = str(row.get("path", "")).strip().strip("/")
        if not rel:
            continue
        folder = base / rel
        if not folder.is_dir() or not is_within(base, folder):
            raise DeploymentError(tr("Model folder not found: {path}").format(path=rel))
        mode = str(row.get("mode", "CPU")).upper()
        if mode not in MODE_TO_DEVICE:
            mode = "CPU"
        options = row_options(row)
        validate_model_options(options, base, rel)
        valid_rows.append({"path": rel, "mode": mode, "options": options,
                           "compact": compact_model_options(options), "alias": row_alias(row)})
    if not valid_rows:
        raise DeploymentError(tr("Select at least one model to serve."))

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    names = deployment_names_for_rows(valid_rows)
    entries: list[DeploymentEntry] = []
    configs: list[dict] = []
    for index, row in enumerate(valid_rows):
        rel, mode = row["path"], row["mode"]
        name = names[rel]
        device = MODE_TO_DEVICE[mode]
        source = base / rel
        container_base = f"/models/{rel}"
        log(tr("Preparing {model} · {device} · API id: {name}").format(model=rel, device=device, name=name), "head")
        graph_file = source / "graph.pbtxt"
        subconfig = source / "subconfig.json"
        xmls = sorted(p for p in source.glob("*.xml") if p.is_file())
        cfg: dict = {"name": name, "base_path": container_base}
        source_kind = "ir"
        category = "other"
        if graph_file.is_file():
            source_kind = "graph"
            try:
                graph_text = graph_file.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise DeploymentError(tr("Cannot read {path}: {error}").format(path=graph_file, error=exc)) from exc
            patched, blocks = graph_with_device(graph_text, device)
            if blocks == 0:
                log(tr("No device selector found in the graph of {model}; OVMS will use its default device.")
                    .format(model=rel), "warn")
            compact = row["compact"]
            fields, plugins = llm_fields_from_options(row["options"], rel)
            candidate, llm_blocks = patch_llm_options(patched, fields, plugins)
            if llm_blocks:
                patched = candidate
            elif compact:
                raise DeploymentError(tr("OpenVINO generation options are only supported for text generation "
                                         "graphs, but {model} has no LLM calculator.").format(model=rel))
            out_graph = f"graph-{index}.pbtxt"
            (target / out_graph).write_text(patched, encoding="utf-8")
            cfg["graph_path"] = f"/deployment/{out_graph}"
            if subconfig.is_file():
                try:
                    raw_sub = json.loads(subconfig.read_text(encoding="utf-8"))
                    patched_sub, sub_text = patch_subconfig(raw_sub, device, container_base)
                except (OSError, ValueError) as exc:
                    raise DeploymentError(tr("Cannot read {path}: {error}").format(path=subconfig, error=exc)) from exc
                out_sub = f"subconfig-{index}.json"
                (target / out_sub).write_text(sub_text, encoding="utf-8")
                cfg["subconfig"] = f"/deployment/{out_sub}"
            category = classify_graph(patched, rel)
        elif ((xmls and (source / "config.json").is_file()) or (source / "model_index.json").is_file()):
            # OVMS can infer the pipeline from Hugging Face metadata and generate its MediaPipe graph.
            source_kind = "configured"
            view = target / str(index)
            view.mkdir(parents=True, exist_ok=True)
            for entry in sorted(source.iterdir(), key=lambda p: p.name):
                if entry.name in ("graph.pbtxt", "subconfig.json", "manifest.json"):
                    continue
                try:
                    (view / entry.name).symlink_to(f"/models/{rel}/{entry.name}")
                except OSError as exc:
                    raise DeploymentError(tr("Cannot prepare {model} for configuration: {error}")
                                          .format(model=rel, error=exc)) from exc
            # Current OVMS rejects --model_name together with --configure; the API id is set in config.json.
            cmd = runtime.run_cmd(
                ["--configure", "--model_path", f"/deployment/{index}", "--target_device", device],
                name=None, detach=False,
                volumes=[(str(base), "/models", "z"), (str(target), "/deployment", "z")],
                user=True, image=image,
            )
            log("$ " + command_preview(cmd), "cmd")
            try:
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise DeploymentError(tr("Could not configure {model} for {device}: {error}")
                                      .format(model=rel, device=device, error=exc)) from exc
            tail = (proc.stdout or "").strip().splitlines()[-12:]
            if proc.returncode != 0:
                for line in tail:
                    log("  " + line, "err")
                raise DeploymentError(tr("Could not configure {model} for {device}.").format(model=rel, device=device))
            generated = view / "graph.pbtxt"
            graph_text = generated.read_text(encoding="utf-8", errors="replace") if generated.is_file() else ""
            if graph_text:
                fields, plugins = llm_fields_from_options(row["options"], rel)
                candidate, llm_blocks = patch_llm_options(graph_text, fields, plugins)
                if llm_blocks:
                    graph_text = candidate
                    generated.write_text(graph_text, encoding="utf-8")
                elif row["compact"]:
                    raise DeploymentError(tr("OpenVINO generation options are only supported for text generation "
                                             "graphs, but {model} has no LLM calculator.").format(model=rel))
            elif row["compact"]:
                raise DeploymentError(tr("OpenVINO generation options are only supported for text generation "
                                         "graphs, but {model} has no graph.").format(model=rel))
            category = classify_graph(graph_text, rel)
            cfg["base_path"] = f"/deployment/{index}"
            if generated.is_file():
                cfg["graph_path"] = f"/deployment/{index}/graph.pbtxt"
        elif xmls:
            source_kind = "ir"
            if row["compact"]:
                raise DeploymentError(tr("OpenVINO generation options are only supported for text generation "
                                         "models, but {model} is a raw IR model.").format(model=rel))
            cfg["target_device"] = device
            if len(xmls) == 1:
                cfg["base_path"] = f"{container_base}/{xmls[0].name}"
            category = classify_graph("", rel)
        else:
            raise DeploymentError(tr("{model} has no OVMS graph and no OpenVINO IR files (.xml/.bin).")
                                  .format(model=rel))
        entries.append(DeploymentEntry(path=rel, name=name, mode=mode, device=device, category=category,
                                       source_kind=source_kind, options=row["compact"], alias=row["alias"]))
        configs.append({"config": cfg})

    (target / "config.json").write_text(json.dumps({"model_config_list": configs}, indent=2), encoding="utf-8")
    info = DeploymentInfo(entries=entries, models_dir=str(base), deploy_dir=str(target))
    (target / "manifest.json").write_text(json.dumps(info.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    _relax_permissions(target)
    return info


def describe_rows(rows: list[dict], models_dir: str | os.PathLike) -> tuple[list[tuple[str, str]], int]:
    """Lightweight pre-flight used by the Server page: [(display path, API name)] and total size."""
    names = deployment_names_for_rows(rows)
    by_path = {m.rel_path: m for m in scan_models(models_dir)}
    total = 0
    pairs: list[tuple[str, str]] = []
    for row in rows:
        path = row["path"]
        pairs.append((path, names.get(path, path)))
        model = by_path.get(path)
        if model:
            total += model.size_bytes
    return pairs, total


def guess_category_for_path(rel_path: str, models_dir: str | os.PathLike) -> str:
    folder = Path(models_dir) / rel_path
    graph = folder / "graph.pbtxt"
    if graph.is_file():
        try:
            return classify_graph(graph.read_text(encoding="utf-8", errors="replace"), rel_path)
        except OSError:
            pass
    return detect_category(rel_path)


def entry_tone(category: str) -> str:
    return CATEGORIES.get(category, CATEGORIES["other"]).tone
