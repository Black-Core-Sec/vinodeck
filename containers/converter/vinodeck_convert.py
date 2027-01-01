#!/usr/bin/env python3
"""Converter container entry point.

Reads /job/request.json, resolves the source (local folder/GGUF or Hugging Face),
exports OpenVINO IR with optimum-cli, validates the result and writes
/job/result.json. Machine-readable progress events are printed to stdout with a
@@VINODECK@@ prefix; regular log lines stay human-readable.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

EVENT_PREFIX = "@@VINODECK@@ "
WRAPPER_VERSION = 1


def emit_event(**event) -> None:
    print(EVENT_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def log(message: str, level: str = "info") -> None:
    print(f"[{level}] {message}", flush=True)


def progress(stage: str, percent: int | None = None, message: str = "") -> None:
    payload = {"type": "progress", "stage": stage}
    if percent is not None:
        payload["percent"] = max(0, min(100, int(percent)))
    if message:
        payload["message"] = message
    emit_event(**payload)


def stage(message: str) -> None:
    log(message)
    emit_event(type="stage", message=message)


def fail(result_path: Path, message: str, code: str = "error", **extra) -> int:
    log(message, "error")
    emit_event(type="error", message=message, code=code)
    write_result(result_path, {"ok": False, "error": message, "code": code, **extra})
    return 1


def write_result(path: Path, payload: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        log(f"Could not write result file: {exc}", "error")


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""
    except Exception:
        return ""


def tool_versions() -> dict:
    return {
        "vinodeck_converter": WRAPPER_VERSION,
        "optimum-intel": package_version("optimum-intel"),
        "optimum": package_version("optimum"),
        "openvino": package_version("openvino"),
        "openvino-tokenizers": package_version("openvino-tokenizers"),
        "huggingface_hub": package_version("huggingface_hub"),
        "transformers": package_version("transformers"),
        "torch": package_version("torch"),
    }


def make_tqdm(emitter):
    """Return a tqdm subclass that reports download progress as events without drawing bars."""
    from tqdm.auto import tqdm as BaseTqdm

    class EventTqdm(BaseTqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
            self._last_percent = -1

        def update(self, n=1):
            result = super().update(n)
            if self.total:
                percent = min(99, int(self.n * 100 / max(1, self.total)))
                if percent >= self._last_percent + 2:
                    self._last_percent = percent
                    desc = self.desc or ""
                    emitter(percent, desc)
            return result

    return EventTqdm


def emit_download_hook():
    def report(percent: int, desc: str) -> None:
        progress("download", percent, f"Downloading {desc}".strip())
    return report


def hf_download_call(func, *args, **kwargs):
    """Call a huggingface_hub download helper and forward progress when supported."""
    tqdm_cls = make_tqdm(emit_download_hook())
    try:
        return func(*args, tqdm_class=tqdm_cls, **kwargs)
    except TypeError:
        return func(*args, **kwargs)


def hf_snapshot(repo_id: str, revision: str, subfolder: str, cache_dir: str) -> Path:
    from huggingface_hub import snapshot_download

    kwargs: dict = {"repo_id": repo_id, "cache_dir": cache_dir}
    if revision:
        kwargs["revision"] = revision
    if subfolder:
        kwargs["allow_patterns"] = [f"{subfolder}/**"]
    path = Path(hf_download_call(snapshot_download, **kwargs))
    return path / subfolder if subfolder else path


def hf_download_file(repo_id: str, filename: str, revision: str, cache_dir: str) -> Path:
    from huggingface_hub import hf_hub_download

    kwargs: dict = {"repo_id": repo_id, "filename": filename, "cache_dir": cache_dir}
    if revision:
        kwargs["revision"] = revision
    return Path(hf_download_call(hf_hub_download, **kwargs))


def resolve_hf_source(source: dict, cache_dir: str, result_path: Path) -> tuple[str, Path, bool] | int:
    """Resolve an HF repository/file request to (kind, local_path, is_gguf)."""
    from huggingface_hub import HfApi

    repo_id = str(source.get("repo_id") or "").strip()
    revision = str(source.get("revision") or "").strip()
    if not repo_id:
        return fail(result_path, "Hugging Face repository id is missing.", "bad_source")

    kind = str(source.get("kind") or "")
    api = HfApi()
    try:
        info = api.model_info(repo_id, revision=revision or None, files_metadata=False)
        all_files = [str(item.rfilename) for item in (info.siblings or [])]
    except Exception as exc:
        return fail(result_path, f"Could not access {repo_id} on Hugging Face: {exc}", "hf_error")

    if kind == "hf_file":
        filename = str(source.get("filename") or "").strip().strip("/")
        if filename not in all_files:
            return fail(result_path, f"File {filename} was not found in {repo_id}.", "file_not_found")
        stage(f"Downloading {repo_id}/{filename}")
        progress("download", 0, f"Downloading {filename}")
        try:
            local = hf_download_file(repo_id, filename, revision, cache_dir)
        except Exception as exc:
            return fail(result_path, f"Could not download {filename}: {exc}", "hf_error")
        return "gguf", local, True

    subfolder = str(source.get("subfolder") or "").strip().strip("/")
    prefix = subfolder + "/" if subfolder else ""
    files = [name for name in all_files if name.startswith(prefix)]
    relative = [name[len(prefix):] for name in files]
    if not relative:
        return fail(result_path, f"No files found in {repo_id}" + (f"/{subfolder}." if subfolder else "."),
                    "empty_repo")

    wanted = str(source.get("file") or "").strip().strip("/")
    if wanted:
        candidates = [wanted, f"{prefix}{wanted}" if prefix else wanted]
        actual = next((item for item in candidates if item in all_files), None)
        if actual is None:
            return fail(result_path, f"File {wanted} was not found in {repo_id}.",
                        "file_not_found", candidates=[r for r in relative if r.lower().endswith(".gguf")])
        if not actual.lower().endswith(".gguf"):
            return fail(result_path, "The selected repository file is not a GGUF file.", "bad_file")
        stage(f"Downloading {repo_id}/{actual}")
        progress("download", 0, f"Downloading {actual}")
        try:
            local = hf_download_file(repo_id, actual, revision, cache_dir)
        except Exception as exc:
            return fail(result_path, f"Could not download {actual}: {exc}", "hf_error")
        return "gguf", local, True

    if "config.json" in relative:
        stage(f"Downloading {repo_id}" + (f"/{subfolder}" if subfolder else ""))
        progress("download", 0, f"Downloading {repo_id}")
        try:
            local = hf_snapshot(repo_id, revision, subfolder, cache_dir)
        except Exception as exc:
            return fail(result_path, f"Could not download {repo_id}: {exc}", "hf_error")
        return "hf_model", local, False

    gguf_files = sorted(name for name in relative if name.lower().endswith(".gguf"))
    if len(gguf_files) == 1:
        chosen = prefix + gguf_files[0]
        stage(f"Downloading {repo_id}/{chosen}")
        progress("download", 0, f"Downloading {gguf_files[0]}")
        try:
            local = hf_download_file(repo_id, chosen, revision, cache_dir)
        except Exception as exc:
            return fail(result_path, f"Could not download {chosen}: {exc}", "hf_error")
        return "gguf", local, True
    if len(gguf_files) > 1:
        return fail(
            result_path,
            f"{repo_id} contains several GGUF files. Specify the file in the repository or paste a direct file link: "
            + ", ".join(gguf_files),
            "multiple_gguf",
            candidates=gguf_files,
        )
    return fail(result_path, f"{repo_id} contains neither config.json nor GGUF files.", "unsupported_repo")


GGUF_SUPPORTED_ARCHITECTURES = {
    "bloom", "deci", "falcon", "gemma2", "gemma3", "gemma4", "gpt2", "gpt_oss", "lfm2", "llama",
    "mamba", "minimax_m2", "mistral", "nemotron", "phi3", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
    "stablelm", "starcoder2",
}
GGUF_VLM_ARCHITECTURES = {
    "clip", "llava", "llava_onevision", "mllama", "minicpmv", "moondream", "paligemma", "qwen2_vl",
    "qwen2_5_vl", "qwen3_vl", "smolvlm", "smolvlm2", "internvl", "internvl_chat", "gemma3_vl",
}
GGUF_TOKENIZER_TYPES = {"gpt2", "llama", "t5", "gemma4"}
_LLAMA3_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN2_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN35_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_GPT4O_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
GGUF_PRE_TOKENIZER_SPLITS = {
    "llama3": _LLAMA3_SPLIT,
    "llama-v3": _LLAMA3_SPLIT,
    "llama-bpe": _LLAMA3_SPLIT,
    "falcon3": _LLAMA3_SPLIT,
    "falcon-h1": _LLAMA3_SPLIT,
    "pixtral": _LLAMA3_SPLIT,
    "midm-2.0": _LLAMA3_SPLIT,
    "lfm2": _LLAMA3_SPLIT,
    "jina-v5-nano": _LLAMA3_SPLIT,
    "dbrx": _LLAMA3_SPLIT,
    "smaug-bpe": _LLAMA3_SPLIT,
    "tekken": _TEKKEN_SPLIT,
    "qwen2": _QWEN2_SPLIT,
    "deepseek-r1-qwen": _QWEN2_SPLIT,
    "kormo": _QWEN2_SPLIT,
    "f2llmv2": _QWEN2_SPLIT,
    "megrez": _QWEN2_SPLIT,
    "qwen35": _QWEN35_SPLIT,
    "gpt-4o": _GPT4O_SPLIT,
    "llama4": _GPT4O_SPLIT,
    "kanana2": _GPT4O_SPLIT,
    "talkie": _GPT4O_SPLIT,
    "minimax-m2": _GPT4O_SPLIT,
}


def _gguf_field(reader, name: str):
    field = reader.fields.get(name)
    if field is None:
        return None
    try:
        return field.contents()
    except Exception:
        return None


def inspect_gguf(path: Path, result_path: Path) -> dict | None:
    """Read GGUF metadata and reject unsupported architectures or missing metadata."""
    try:
        from gguf import GGUFReader
    except Exception as exc:
        return fail(result_path, f"The GGUF helper is not available: {exc}", "tool_error")
    try:
        reader = GGUFReader(str(path))
    except Exception as exc:
        return fail(result_path, f"Could not read {path.name} as GGUF: {exc}", "bad_source")
    architecture = str(_gguf_field(reader, "general.architecture") or "").strip().lower()
    tokenizer_type = str(_gguf_field(reader, "tokenizer.ggml.model") or "").strip().lower()
    pre_tokenizer_type = str(_gguf_field(reader, "tokenizer.ggml.pre") or "").strip().lower()
    tokens = _gguf_field(reader, "tokenizer.ggml.tokens")
    has_tokens = tokens is not None and len(tokens) > 0
    del reader
    if not architecture:
        return fail(result_path, "The GGUF file has no general.architecture metadata.", "missing_metadata")
    if architecture in GGUF_VLM_ARCHITECTURES:
        return fail(
            result_path,
            f"{path.name} is a multimodal/VLM GGUF ({architecture}). Convert the original Hugging Face model "
            "repository instead; GGUF conversion currently supports text-generation LLM GGUFs only.",
            "unsupported_architecture",
        )
    if architecture not in GGUF_SUPPORTED_ARCHITECTURES:
        return fail(
            result_path,
            f"Unsupported GGUF architecture: {architecture}. Supported architectures: "
            + ", ".join(sorted(GGUF_SUPPORTED_ARCHITECTURES)),
            "unsupported_architecture",
        )
    if not tokenizer_type or not has_tokens:
        return fail(result_path, "The GGUF file is missing tokenizer metadata (vocabularies or tokenizer type).",
                    "missing_metadata")
    if tokenizer_type not in GGUF_TOKENIZER_TYPES:
        return fail(result_path, f"Unsupported GGUF tokenizer type: {tokenizer_type}.", "unsupported_tokenizer")
    return {
        "architecture": architecture,
        "tokenizer_type": tokenizer_type,
        "pre_tokenizer_type": pre_tokenizer_type,
    }


def patch_gguf_tokenizer(tokenizer, info: dict) -> None:
    """Fix decoders from Transformers' GGUF conversion so OpenVINO Tokenizers can convert them."""
    if info.get("tokenizer_type") != "gpt2":
        return
    from tokenizers import Regex, decoders, pre_tokenizers

    backend = tokenizer.backend_tokenizer
    # Transformers 5.15 adds a SentencePiece-style decoder sequence after a byte-level decoder for
    # GPT-2 style GGUFs. OpenVINO Tokenizers cannot lower that sequence to a detokenizer model.
    backend.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    split = GGUF_PRE_TOKENIZER_SPLITS.get(info.get("pre_tokenizer_type") or "")
    if split:
        backend.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(split), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])


def convert_gguf_to_hf(gguf_path: Path, hf_dir: Path, info: dict, result_path: Path) -> int:
    """Dequantize a GGUF file into a Hugging Face folder suitable for optimum-cli export."""
    import gc

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    stage(f"Loading GGUF {gguf_path.name} ({info['architecture']})")
    progress("convert", 32, "Dequantizing GGUF weights")
    parent = str(gguf_path.parent)
    filename = gguf_path.name
    try:
        AutoConfig.from_pretrained(parent, gguf_file=filename, trust_remote_code=False)
    except Exception as exc:
        return fail(result_path, f"Unsupported GGUF model metadata: {exc}", "unsupported_architecture")
    try:
        tokenizer = AutoTokenizer.from_pretrained(parent, gguf_file=filename, trust_remote_code=False)
        patch_gguf_tokenizer(tokenizer, info)
    except Exception as exc:
        return fail(result_path, f"Could not load the GGUF tokenizer: {exc}", "unsupported_tokenizer")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            parent, gguf_file=filename, trust_remote_code=False, dtype=torch.float16, low_cpu_mem_usage=True)
    except Exception as exc:
        return fail(result_path, f"Unsupported GGUF model architecture: {exc}", "unsupported_architecture")
    try:
        if hf_dir.exists():
            shutil.rmtree(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(hf_dir, safe_serialization=True)
        tokenizer.save_pretrained(hf_dir)
    except Exception as exc:
        return fail(result_path, f"Could not save the dequantized Hugging Face model: {exc}", "io_error")
    finally:
        del model
        gc.collect()
    progress("convert", 55, "Dequantized GGUF model saved")
    log(f"Saved dequantized model to {hf_dir}")
    return 0


def build_optimum_command(model_path: Path | str, output_dir: Path, task: str, weight_format: str,
                          group_size: int = 0, ratio: float = 0.0, *, is_gguf: bool = False) -> list[str]:
    executable = shutil.which("optimum-cli") or "optimum-cli"
    cmd = [executable, "export", "openvino", "--model", str(model_path)]
    selected_task = task or ("text-generation-with-past" if is_gguf else "")
    if selected_task:
        cmd += ["--task", selected_task]
    if weight_format:
        cmd += ["--weight-format", str(weight_format)]
    if group_size:
        cmd += ["--group-size", str(int(group_size))]
    if ratio:
        cmd += ["--ratio", str(float(ratio))]
    cmd.append(str(output_dir))
    return cmd


def run_optimum(cmd: list[str], result_path: Path) -> int:
    """Run optimum-cli, stream useful output and emit conversion progress events."""
    log("$ " + " ".join(cmd))
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
    except OSError as exc:
        return fail(result_path, f"Could not start optimum-cli: {exc}", "tool_error")
    last_percent = -1
    tail: list[str] = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        tail.append(line.strip())
        if len(tail) > 20:
            tail.pop(0)
        # Keep logs readable: hide tqdm bars, keep meaningful messages.
        if re.search(r"\d+%\|", line) or "it/s]" in line or "s/it]" in line:
            match = re.search(r"(\d+)%", line)
            if match:
                pct = int(match.group(1))
                if pct >= last_percent + 5:
                    last_percent = pct
                    progress("convert", 30 + int(pct * 65 / 100), line.strip())
            continue
        print(line, flush=True)
        if "Error" in line or "error" in line or "Traceback" in line:
            emit_event(type="log", message=line.strip(), level="warn")
    rc = proc.wait()
    if rc != 0:
        message = " ".join(tail[-4:]) if tail else f"optimum-cli exited with code {rc}"
        return fail(result_path, f"Conversion failed: {message}", "conversion_failed")
    return 0


_PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
_NON_WEIGHT_PREFIXES = ("training_args", "optimizer", "scheduler", "rng_state")


def find_pickle_weight_dirs(model_dir: Path) -> list[Path]:
    """Directories that contain pickle weights but no safetensors counterpart."""
    candidates: set[Path] = set()
    if not model_dir.is_dir():
        return []
    for path in model_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in _PICKLE_SUFFIXES:
            continue
        if suffix == ".bin" and path.name.lower().startswith(_NON_WEIGHT_PREFIXES):
            continue
        candidates.add(path.parent)
    unsafe: list[Path] = []
    for directory in sorted(candidates):
        if not any(item.suffix.lower() == ".safetensors" for item in directory.glob("*") if item.is_file()):
            unsafe.append(directory)
    return unsafe


def validate_weight_safety(model_dir: Path, result_path: Path, *, allow_pickle: bool = False) -> int:
    """Reject pickle weight files unless the user explicitly allowed them."""
    unsafe = find_pickle_weight_dirs(model_dir)
    if not unsafe:
        return 0
    folders = ", ".join(str(path.relative_to(model_dir)) if path != model_dir else "."
                        for path in unsafe[:4])
    if not allow_pickle:
        return fail(
            result_path,
            f"The model contains pickle weight files (*.bin/*.pt) without safetensors in: {folders}. "
            "Re-save the model in safetensors format or enable “Allow pickle weights” to convert it anyway.",
            "pickle_weights",
        )
    log(f"Pickle weights are allowed in {model_dir.name} ({folders}); only convert models from trusted sources.",
        "warn")
    emit_event(type="log", level="warn",
               message="Pickle weights are enabled; only convert models from trusted sources.")
    return 0


TOKENIZER_REQUIRED_TASKS = {
    "text-generation",
    "text-generation-with-past",
    "image-text-to-text",
    "feature-extraction",
    "text-classification",
    "token-classification",
    "question-answering",
    "fill-mask",
    "automatic-speech-recognition",
    "text-to-image",
    "image-to-image",
    "text-to-speech",
    "summarization",
    "translation",
}
DETOKENIZER_REQUIRED_TASKS = {
    "text-generation",
    "text-generation-with-past",
    "image-text-to-text",
    "automatic-speech-recognition",
    "summarization",
    "translation",
}
_TOKENIZER_ASSET_NAMES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    "sentencepiece.bpe.model",
)
_GENERATIVE_ARCHITECTURE_MARKERS = (
    "ForCausalLM",
    "LMHeadModel",
    "ForConditionalGeneration",
    "ForSeq2SeqLM",
    "ForSpeechSeq2Seq",
    "ForTextTo",
    "ForTextGeneration",
)


def has_openvino_ir(output_dir: Path, stem: str) -> bool:
    """Whether an OpenVINO IR pair (stem.xml + stem.bin) exists anywhere in the output."""
    if not output_dir.is_dir():
        return False
    for xml_path in output_dir.rglob(f"{stem}.xml"):
        if xml_path.with_suffix(".bin").is_file():
            return True
    return False


def source_has_tokenizer(model_dir: Path) -> bool:
    """Best-effort check for tokenizer assets in a Hugging Face model folder."""
    if not model_dir.is_dir():
        return False
    try:
        bases = [model_dir] + [entry for entry in model_dir.iterdir() if entry.is_dir()]
    except OSError:
        return False
    model_index = model_dir / "model_index.json"
    if model_index.is_file():
        try:
            data = json.loads(model_index.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict) and any("tokenizer" in str(key).lower() and value is not None
                                          for key, value in data.items()):
            return True
    return any((base / name).is_file() for base in bases for name in _TOKENIZER_ASSET_NAMES)


def looks_generative(model_dir: Path) -> bool:
    """Whether an auto-detected model is likely to produce text (needs a detokenizer)."""
    if (model_dir / "generation_config.json").is_file():
        return True
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    return any(any(marker in str(name) for marker in _GENERATIVE_ARCHITECTURE_MARKERS)
               for name in architectures)


def validate_output(output_dir: Path, result_path: Path, *, task: str = "",
                    source_dir: Path | None = None) -> int:
    if not output_dir.is_dir():
        return fail(result_path, "optimum-cli finished without creating the output folder.", "empty_output")
    xml_files = list(output_dir.rglob("*.xml"))
    bin_files = list(output_dir.rglob("*.bin"))
    if not xml_files or not bin_files:
        return fail(result_path, "The output does not contain OpenVINO IR files (.xml + .bin).", "invalid_output")
    task = str(task or "").strip().lower()
    source = Path(source_dir) if source_dir else None
    has_tokenizer = bool(source and source_has_tokenizer(source))
    needs_tokenizer = task in TOKENIZER_REQUIRED_TASKS or (not task and has_tokenizer)
    needs_detokenizer = task in DETOKENIZER_REQUIRED_TASKS or (
        not task and has_tokenizer and source is not None and looks_generative(source))
    if needs_tokenizer and not has_openvino_ir(output_dir, "openvino_tokenizer"):
        return fail(
            result_path,
            "The model was exported, but the OpenVINO tokenizer IR (openvino_tokenizer.xml) was not created. "
            "OVMS needs it to process prompts for this task. This usually means the tokenizer is not compatible "
            "with OpenVINO Tokenizers or tokenizer files are missing from the source; conversion was stopped "
            "instead of producing a model that fails at request time.",
            "missing_tokenizer",
        )
    if needs_detokenizer and not has_openvino_ir(output_dir, "openvino_detokenizer"):
        return fail(
            result_path,
            "The model was exported, but the OpenVINO detokenizer IR (openvino_detokenizer.xml) was not created. "
            "OVMS needs it to decode generated text for this task; conversion was stopped instead of producing "
            "a model that fails at request time.",
            "missing_detokenizer",
        )
    return 0


def write_metadata(output_dir: Path, request: dict, gguf_info: dict | None = None,
                   task: str | None = None) -> None:
    source = request.get("source") or {}
    metadata = {
        "converter": "vinodeck",
        "wrapper_version": WRAPPER_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source,
        "task": task if task is not None else (request.get("task") or ""),
        "weight_format": request.get("weight_format") or "",
        "group_size": request.get("group_size") or 0,
        "ratio": request.get("ratio") or 0.0,
        "gguf": gguf_info or {},
        "tools": tool_versions(),
    }
    try:
        (output_dir / "vinodeck_conversion.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        log(f"Could not write conversion metadata: {exc}", "warn")


def run(request_path: Path) -> int:
    request_path = Path(request_path)
    result_path = Path("/job/result.json")
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return fail(result_path, f"Could not read request file: {exc}", "bad_request")
    if not isinstance(request, dict):
        return fail(result_path, "The request file is not a JSON object.", "bad_request")

    result_path = Path(str(request.get("result_path") or result_path))
    output_dir = Path(str(request.get("output_dir") or "/output/model"))
    cache_dir = Path(str(request.get("cache_dir") or "/cache/hf"))
    source = request.get("source") or {}
    kind = str(source.get("kind") or "")
    task = str(request.get("task") or "")
    weight_format = str(request.get("weight_format") or "int4")
    group_size = int(request.get("group_size") or 0)
    ratio = float(request.get("ratio") or 0.0)
    allow_pickle = bool(request.get("allow_pickle"))

    try:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return fail(result_path, f"Could not prepare output folders: {exc}", "io_error")

    try:
        if kind == "local_dir":
            local = Path(str(source.get("path") or "/input"))
            if not (local / "config.json").is_file() and not (local / "model_index.json").is_file():
                return fail(result_path, "The input folder has no config.json.", "bad_source")
            model_path, is_gguf, resolved_kind = local, False, "hf_model"
            stage(f"Converting local model {local.name}")
        elif kind == "local_file":
            local = Path(str(source.get("path") or "/input/model.gguf"))
            if not local.is_file():
                return fail(result_path, f"GGUF file not found: {local}", "bad_source")
            if not local.name.lower().endswith(".gguf"):
                return fail(result_path, "Expected a .gguf file.", "bad_source")
            try:
                with local.open("rb") as handle:
                    if handle.read(4) != b"GGUF":
                        return fail(result_path, f"{local.name} is not a valid GGUF file.", "bad_source")
            except OSError as exc:
                return fail(result_path, f"Cannot read {local}: {exc}", "io_error")
            model_path, is_gguf, resolved_kind = local, True, "gguf"
            stage(f"Converting local GGUF {local.name}")
        elif kind in ("hf_repo", "hf_file"):
            resolved = resolve_hf_source(source, str(cache_dir), result_path)
            if isinstance(resolved, int):
                return resolved
            resolved_kind, model_path, is_gguf = resolved
            stage(f"Preparing {resolved_kind} from Hugging Face")
        else:
            return fail(result_path, "Unsupported source kind.", "bad_request")

        gguf_hf_dir: Path | None = None
        gguf_info: dict | None = None
        if is_gguf:
            if task and task != "text-generation-with-past":
                if task == "image-text-to-text":
                    return fail(result_path, "GGUF conversion of multimodal/VLM models is not supported. Convert "
                                            "the Hugging Face repository instead.", "unsupported_task")
                return fail(result_path, "GGUF conversion supports text-generation models only "
                                        "(task text-generation-with-past).", "unsupported_task")
            inspected = inspect_gguf(Path(model_path), result_path)
            if isinstance(inspected, int):
                return inspected
            gguf_info = inspected
            log("GGUF weights are dequantized and will be re-quantized with the selected weight format; "
                "the output precision may differ from the original GGUF quantization.", "warn")
            emit_event(type="log", level="warn",
                       message="GGUF weights are dequantized and re-quantized; output precision may differ from "
                               "the original quantization.")
            gguf_hf_dir = output_dir.parent / "gguf-hf"
            rc = convert_gguf_to_hf(Path(model_path), gguf_hf_dir, gguf_info, result_path)
            if rc != 0:
                return rc
            model_path = gguf_hf_dir
            task = task or "text-generation-with-past"
        else:
            rc = validate_weight_safety(Path(model_path), result_path, allow_pickle=allow_pickle)
            if rc != 0:
                return rc
        progress("convert", 58 if is_gguf else 30, "Exporting OpenVINO IR")
        cmd = build_optimum_command(model_path, output_dir, task, weight_format, group_size, ratio,
                                    is_gguf=is_gguf)
        rc = run_optimum(cmd, result_path)
        if rc != 0:
            return rc
        if gguf_hf_dir is not None:
            shutil.rmtree(gguf_hf_dir, ignore_errors=True)
        progress("validate", 97, "Checking OpenVINO IR")
        rc = validate_output(
            output_dir,
            result_path,
            task=task,
            source_dir=None if is_gguf else Path(model_path),
        )
        if rc != 0:
            return rc
        write_metadata(output_dir, request, gguf_info, task=task)
        files = sorted(p.name for p in output_dir.iterdir() if p.is_file())
        progress("done", 100, "Conversion finished")
        write_result(result_path, {"ok": True, "output_dir": str(output_dir), "files": files,
                                   "kind": resolved_kind})
        log("Conversion finished successfully.")
        return 0
    except Exception as exc:
        traceback.print_exc()
        return fail(result_path, f"Conversion failed: {exc}", "internal_error")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    request = Path(args[0]) if args else Path("/job/request.json")
    return run(request)


if __name__ == "__main__":
    raise SystemExit(main())
