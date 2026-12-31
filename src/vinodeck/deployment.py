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
from .models import (CATEGORIES, classify_graph, deployment_names, detect_category, is_within, scan_models,
                     task_for_category)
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
        valid_rows.append({"path": rel, "mode": mode})
    if not valid_rows:
        raise DeploymentError(tr("Select at least one model to serve."))

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    names = deployment_names([row["path"] for row in valid_rows])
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
            cmd = runtime.run_cmd(
                ["--configure", "--model_path", f"/deployment/{index}", "--model_name", name,
                 "--target_device", device],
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
            category = classify_graph(graph_text, rel)
            cfg["base_path"] = f"/deployment/{index}"
            if generated.is_file():
                cfg["graph_path"] = f"/deployment/{index}/graph.pbtxt"
        elif xmls:
            source_kind = "ir"
            cfg["target_device"] = device
            if len(xmls) == 1:
                cfg["base_path"] = f"{container_base}/{xmls[0].name}"
            category = classify_graph("", rel)
        else:
            raise DeploymentError(tr("{model} has no OVMS graph and no OpenVINO IR files (.xml/.bin).")
                                  .format(model=rel))
        entries.append(DeploymentEntry(path=rel, name=name, mode=mode, device=device, category=category,
                                       source_kind=source_kind))
        configs.append({"config": cfg})

    (target / "config.json").write_text(json.dumps({"model_config_list": configs}, indent=2), encoding="utf-8")
    info = DeploymentInfo(entries=entries, models_dir=str(base), deploy_dir=str(target))
    (target / "manifest.json").write_text(json.dumps(info.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    _relax_permissions(target)
    return info


def describe_rows(rows: list[dict], models_dir: str | os.PathLike) -> tuple[list[tuple[str, str]], int]:
    """Lightweight pre-flight used by the Server page: [(display path, API name)] and total size."""
    names = deployment_names([row["path"] for row in rows])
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
