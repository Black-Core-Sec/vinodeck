"""Model converter tests: source parsing, conversion jobs, container execution and wrapper helpers."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vinodeck import config
from vinodeck import converter as conv
from vinodeck.config import Settings
from vinodeck.runtime import ContainerRuntime

ROOT = Path(__file__).resolve().parents[1]
WRAPPER_PATH = ROOT / "containers" / "converter" / "vinodeck_convert.py"


def load_wrapper():
    spec = importlib.util.spec_from_file_location("vinodeck_convert_under_test", WRAPPER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def wrapper():
    return load_wrapper()


def _make_folder(tmp_path: Path, name: str = "model") -> Path:
    folder = tmp_path / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    return folder


def _make_gguf(tmp_path: Path, name: str = "model.gguf") -> Path:
    path = tmp_path / name
    path.write_bytes(b"GGUF" + b"\x00" * 32)
    return path


class FakeTask:
    def __init__(self, lines: list[str] | None = None, *, write_result: dict | None = None,
                 xml: bool = True, cancel: bool = False, rc: int = 0):
        self.lines = lines or []
        self.write_result = write_result
        self.xml = xml
        self._cancel = cancel
        self.rc = rc
        self.progress: list[int] = []
        self.messages: list[tuple[str, str]] = []
        self.commands: list[list[str]] = []
        self.cancelled_calls = 0

    def set_progress(self, value: int) -> None:
        self.progress.append(int(value))

    def write(self, text: str, level: str = "info") -> None:
        self.messages.append((str(text), level))

    def info(self, text: str) -> None:
        self.write(text, "info")

    def head(self, text: str) -> None:
        self.write(text, "head")

    def ok(self, text: str) -> None:
        self.write(text, "ok")

    def err(self, text: str) -> None:
        self.write(text, "err")

    def cmd(self, text: str) -> None:
        self.write(text, "cmd")

    def cancelled(self) -> bool:
        self.cancelled_calls += 1
        return self._cancel

    def run_cmd(self, cmd, on_line=None):
        self.commands.append(list(cmd))

        job = None
        staging = None
        for argument in cmd:
            text = str(argument)
            if ":/job:z" in text:
                job = Path(text.split(":/job:z")[0])
            if ":/output:z" in text:
                staging = Path(text.split(":/output:z")[0])
        for line in self.lines:
            if on_line:
                on_line(line)
        if self.xml and staging is not None and not self._cancel:
            output = staging / "model"
            output.mkdir(parents=True, exist_ok=True)
            (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
            (output / "openvino_model.bin").write_bytes(b"0")
        if self.write_result is not None and job is not None and not self._cancel:
            (job / "result.json").write_text(json.dumps(self.write_result), encoding="utf-8")
        return self.rc


class FakeConverterRuntime(ContainerRuntime):
    def __init__(self):
        super().__init__("__fake_docker__")
        self.converter_calls: list[dict] = []
        self.removed: list[str] = []

    def converter_cmd(self, **kwargs):
        self.converter_calls.append(kwargs)
        self.kind = "docker"
        return self.run_cmd([], name=kwargs["name"], detach=False, image=kwargs["image"],
                            volumes=[(kwargs["job_dir"], "/job", "z"),
                                     (kwargs["staging_dir"], "/output", "z"),
                                     (kwargs["cache_dir"], "/cache", "z")],
                            user=True, network="none" if kwargs.get("source_volume") else None)

    def remove_container(self, name, force=True):
        self.removed.append(name)
        return True, ""


# --------------------------------------------------------------------------- parsing / validation
class TestSourceParsing:
    def test_local_folder_and_gguf(self, tmp_path):
        folder = _make_folder(tmp_path)
        gguf = _make_gguf(tmp_path)
        parsed = conv.parse_source(str(folder))
        assert parsed.kind == "folder" and parsed.path == str(folder)
        parsed = conv.parse_source(str(gguf))
        assert parsed.kind == "gguf" and parsed.path == str(gguf)
        parsed = conv.parse_source(f"file://{folder}")
        assert parsed.kind == "folder" and Path(parsed.path) == folder.resolve()
        parsed = conv.parse_source(f"file://{gguf}")
        assert parsed.kind == "gguf" and Path(parsed.path) == gguf.resolve()

    def test_local_errors(self, tmp_path):
        with pytest.raises(conv.ConversionError, match="Enter a model source"):
            conv.parse_source("   ")
        with pytest.raises(conv.ConversionError, match="Path not found"):
            conv.parse_source(str(tmp_path / "missing"))
        other = tmp_path / "model.bin"
        other.write_bytes(b"x")
        with pytest.raises(conv.ConversionError, match="Only GGUF files"):
            conv.parse_source(str(other))

    def test_hf_repository_links(self):
        parsed = conv.parse_source("https://huggingface.co/Qwen/Qwen3-8B")
        assert parsed.kind == "hf_repo" and parsed.repo_id == "Qwen/Qwen3-8B"
        assert parsed.revision == "" and parsed.subfolder == ""
        parsed = conv.parse_source("huggingface.co/Qwen/Qwen3-8B/tree/v1.0/quant")
        assert parsed.kind == "hf_repo" and parsed.revision == "v1.0" and parsed.subfolder == "quant"
        parsed = conv.parse_source("https://hf.co/org/model@main")
        assert parsed.kind == "hf_repo" and parsed.repo_id == "org/model" and parsed.revision == "main"
        parsed = conv.parse_source("org/model")
        assert parsed.kind == "hf_repo" and parsed.repo_id == "org/model"

    def test_hf_file_links_and_ids(self):
        parsed = conv.parse_source("https://huggingface.co/org/model/blob/main/model-Q4_K_M.gguf")
        assert parsed.kind == "hf_file" and parsed.repo_id == "org/model"
        assert parsed.revision == "main" and parsed.filename == "model-Q4_K_M.gguf"
        parsed = conv.parse_source("https://huggingface.co/org/model/resolve/v2/sub/model.gguf")
        assert parsed.kind == "hf_file" and parsed.filename == "sub/model.gguf" and parsed.revision == "v2"
        parsed = conv.parse_source("org/model/model.gguf")
        assert parsed.kind == "hf_file" and parsed.repo_id == "org/model" and parsed.filename == "model.gguf"

    def test_hf_link_errors(self):
        with pytest.raises(conv.ConversionError, match="Only Hugging Face links"):
            conv.parse_source("https://example.com/org/model")
        with pytest.raises(conv.ConversionError, match="Dataset links"):
            conv.parse_source("https://huggingface.co/datasets/org/data")
        with pytest.raises(conv.ConversionError, match="GGUF files"):
            conv.parse_source("https://huggingface.co/org/model/blob/main/weights.safetensors")
        with pytest.raises(conv.ConversionError, match="Unsupported Hugging Face link"):
            conv.parse_source("https://huggingface.co/org/model/settings")

    def test_validate_source(self, tmp_path):
        folder = _make_folder(tmp_path)
        conv.validate_source(conv.parse_source(str(folder)))
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(conv.ConversionError, match="config.json"):
            conv.validate_source(conv.ConversionSource(raw=str(empty), kind="folder", path=str(empty)))
        graph_folder = tmp_path / "graph"
        graph_folder.mkdir()
        (graph_folder / "graph.pbtxt").write_text("x", encoding="utf-8")
        with pytest.raises(conv.ConversionError, match="already a MediaPipe graph"):
            conv.validate_source(conv.ConversionSource(raw="", kind="folder", path=str(graph_folder)))
        ir_folder = tmp_path / "ir"
        ir_folder.mkdir()
        (ir_folder / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        (ir_folder / "config.json").write_text("{}", encoding="utf-8")
        with pytest.raises(conv.ConversionError, match="already contains OpenVINO IR"):
            conv.validate_source(conv.ConversionSource(raw="", kind="folder", path=str(ir_folder)))

        gguf = _make_gguf(tmp_path)
        conv.validate_source(conv.parse_source(str(gguf)))
        bad = tmp_path / "bad.gguf"
        bad.write_bytes(b"NOTG" + b"\x00" * 20)
        with pytest.raises(conv.ConversionError, match="not a valid GGUF"):
            conv.validate_source(conv.ConversionSource(raw="", kind="gguf", path=str(bad)))
        wrong = tmp_path / "wrong.bin"
        wrong.write_bytes(b"GGUF")
        with pytest.raises(conv.ConversionError, match="Expected a .gguf"):
            conv.validate_source(conv.ConversionSource(raw="", kind="gguf", path=str(wrong)))
        with pytest.raises(conv.ConversionError, match="GGUF file not found"):
            conv.validate_source(conv.ConversionSource(raw="", kind="gguf", path=str(tmp_path / "nope.gguf")))

    def test_default_and_normalized_names(self, tmp_path):
        assert conv.normalize_model_name("Qwen3 8B instruct") == "Qwen3_8B_instruct-ov"
        assert conv.normalize_model_name("Qwen3-8B-int4-ov") == "Qwen3-8B-int4-ov"
        with pytest.raises(conv.ConversionError):
            conv.normalize_model_name("!!!")
        folder = _make_folder(tmp_path, "My Model")
        assert conv.default_model_name(conv.parse_source(str(folder))) == "My_Model-ov"
        gguf = _make_gguf(tmp_path, "tiny-q4.gguf")
        assert conv.default_model_name(conv.parse_source(str(gguf))) == "tiny-q4-ov"
        assert conv.default_model_name(conv.parse_source("org/Some-Model")) == "Some-Model-ov"
        assert conv.default_model_name(conv.parse_source("org/repo/model-Q4.gguf")) == "model-Q4-ov"

    def test_make_plan_options_and_gguf_limits(self, tmp_path):
        folder = _make_folder(tmp_path)
        source = conv.parse_source(str(folder))
        plan = conv.make_plan(source)
        assert plan.model_name == "model-ov" and plan.weight_format == "int4" and plan.task == ""
        plan = conv.make_plan(source, "Custom", task="feature-extraction", weight_format="int8",
                              group_size=64, ratio=0.5)
        assert plan.model_name == "Custom-ov" and plan.task == "feature-extraction"
        assert plan.group_size == 64 and plan.ratio == 0.5
        for kwargs, match in [
            ({"task": "bogus"}, "Unsupported conversion task"),
            ({"weight_format": "int2"}, "Unsupported weight format"),
            ({"group_size": 257}, "Group size"),
            ({"group_size": "x"}, "Group size"),
            ({"ratio": 1.5}, "Ratio"),
            ({"ratio": "x"}, "Ratio"),
            ({"file": "../x.gguf"}, "Invalid path"),
            ({"file": "weights.bin"}, "repository file can only"),
        ]:
            with pytest.raises(conv.ConversionError, match=match):
                conv.make_plan(source, **kwargs)
        with pytest.raises(conv.ConversionError, match="must be a .gguf"):
            conv.make_plan(conv.parse_source("org/repo"), file="weights.bin")

        gguf = _make_gguf(tmp_path)
        gguf_source = conv.parse_source(str(gguf))
        plan = conv.make_plan(gguf_source, task="text-generation-with-past")
        assert plan.task == "text-generation-with-past"
        with pytest.raises(conv.ConversionError, match="multimodal/VLM"):
            conv.make_plan(gguf_source, task="image-text-to-text")
        with pytest.raises(conv.ConversionError, match="supports text-generation"):
            conv.make_plan(gguf_source, task="feature-extraction")

        hf_repo = conv.parse_source("org/repo")
        plan = conv.make_plan(hf_repo, file="model-Q4_K_M.gguf")
        assert plan.file == "model-Q4_K_M.gguf"
        with pytest.raises(conv.ConversionError):
            conv.make_plan(gguf_source, file="model.gguf")


# --------------------------------------------------------------------------- jobs / runtime
class TestJobsAndRequests:
    def test_create_load_list_and_request(self, tmp_path, isolated_env):
        source_folder = _make_folder(tmp_path, "source")
        models = tmp_path / "models"
        plan = conv.make_plan(conv.parse_source(str(source_folder)), "Test Model")
        job = conv.create_job(plan, models, job_id="job-one")
        assert job.id == "job-one" and job.status == "queued"
        assert job.destination == "OpenVINO/Test_Model-ov"
        assert (conv.job_dir(job.id) / "job.json").is_file()
        request = json.loads((conv.job_dir(job.id) / "request.json").read_text())
        assert request["source"] == {"kind": "local_dir", "path": "/input"}
        assert request["output_dir"] == "/output/model"
        assert request["result_path"] == "/job/result.json"
        assert conv.job_result_file(job.id).name == "result.json"
        assert conv.staging_root(str(models), job.id).is_dir()
        assert conv.source_volume_for_job(job) == (str(source_folder.resolve()), "/input", "ro,z")

        loaded = conv.load_job(job.id)
        assert loaded is not None and loaded.model_name == job.model_name
        listed = conv.list_jobs()
        assert [item.id for item in listed] == [job.id]
        # Broken job folders are ignored.
        broken = config.conversions_dir() / "broken"
        broken.mkdir()
        (broken / "job.json").write_text("{", encoding="utf-8")
        assert [item.id for item in conv.list_jobs()] == [job.id]

    def test_existing_destination_is_rejected_and_staging_cleaned(self, tmp_path):
        source_folder = _make_folder(tmp_path, "source")
        models = tmp_path / "models"
        existing = models / "OpenVINO" / "source-ov"
        existing.mkdir(parents=True)
        plan = conv.make_plan(conv.parse_source(str(source_folder)))
        with pytest.raises(conv.ConversionError, match="already exists"):
            conv.create_job(plan, models)
        assert list(models.iterdir()) == [models / "OpenVINO"]

        job = conv.create_job(plan, tmp_path / "other-models", job_id="cleanup")
        conv.cleanup_staging(str(tmp_path / "other-models"), job.id)
        assert not conv.staging_root(str(tmp_path / "other-models"), job.id).exists()

    def test_requests_for_all_sources(self, tmp_path):
        folder = _make_folder(tmp_path)
        models = tmp_path / "models"
        base_kwargs = {"weight_format": "int8", "group_size": 32, "ratio": 0.25}

        gguf = _make_gguf(tmp_path)
        jobs = [
            conv.create_job(conv.make_plan(conv.parse_source(str(gguf)), **base_kwargs), models, job_id="g"),
            conv.create_job(conv.make_plan(conv.parse_source("org/repo@v1"), file="sub/q4.gguf"),
                            models, job_id="r"),
            conv.create_job(conv.make_plan(conv.parse_source("https://huggingface.co/org/repo/blob/main/q4.gguf")),
                            models, job_id="f"),
        ]
        g_req = conv.request_for_job(jobs[0])
        assert g_req["source"] == {"kind": "local_file", "path": "/input/model.gguf"}
        assert g_req["weight_format"] == "int8" and g_req["group_size"] == 32 and g_req["ratio"] == 0.25
        assert conv.source_volume_for_job(jobs[0]) == (str(gguf.resolve()), "/input/model.gguf", "ro,z")
        r_req = conv.request_for_job(jobs[1])
        assert r_req["source"] == {"kind": "hf_repo", "repo_id": "org/repo", "revision": "v1",
                                   "subfolder": "", "file": "sub/q4.gguf"}
        assert conv.source_volume_for_job(jobs[1]) is None
        f_req = conv.request_for_job(jobs[2])
        assert f_req["source"] == {"kind": "hf_file", "repo_id": "org/repo", "revision": "main",
                                   "filename": "q4.gguf"}

        bad_plan = conv.ConversionPlan(source=conv.parse_source(str(folder)), model_name="../../escape")
        with pytest.raises(conv.ConversionError, match="inside the model library"):
            conv.create_job(bad_plan, models)

    def test_allow_pickle_is_persisted_and_sent(self, tmp_path):
        source_folder = _make_folder(tmp_path, "source")
        models = tmp_path / "models"
        plan = conv.make_plan(conv.parse_source(str(source_folder)), allow_pickle=True)
        assert plan.allow_pickle is True
        job = conv.create_job(plan, models, job_id="pickle-job")
        assert job.allow_pickle is True
        assert conv.request_for_job(job)["allow_pickle"] is True
        loaded = conv.load_job(job.id)
        assert loaded is not None and loaded.allow_pickle is True
        request = json.loads((conv.job_dir(job.id) / "request.json").read_text())
        assert request["allow_pickle"] is True

    def test_event_parser_and_output_validation(self, tmp_path):
        assert conv.parse_event_line('@@VINODECK@@ {"type":"progress","percent":42}') == {
            "type": "progress", "percent": 42}
        assert conv.parse_event_line("plain line") is None
        assert conv.parse_event_line("@@VINODECK@@ {broken") is None
        assert conv.parse_event_line("@@VINODECK@@ [1, 2]") is None

        folder = tmp_path / "out"
        with pytest.raises(conv.ConversionError, match="without producing"):
            conv.validate_openvino_output(folder)
        folder.mkdir()
        with pytest.raises(conv.ConversionError, match="does not contain OpenVINO IR"):
            conv.validate_openvino_output(folder)
        (folder / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        with pytest.raises(conv.ConversionError):
            conv.validate_openvino_output(folder)
        (folder / "openvino_model.bin").write_bytes(b"0")
        conv.validate_openvino_output(folder)

    def test_disk_space_checks(self, tmp_path, monkeypatch):
        models = tmp_path / "models"
        monkeypatch.setattr(conv.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1024))
        with pytest.raises(conv.ConversionError, match="Not enough free disk space"):
            conv.check_disk_space(models)
        monkeypatch.setattr(conv.shutil, "disk_usage", lambda _path: SimpleNamespace(free=5 * 1024 ** 3))
        warning = conv.check_disk_space(models)
        assert "Low disk space" in warning
        monkeypatch.setattr(conv.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 * 1024 ** 3))
        assert conv.check_disk_space(models) == ""

    def test_converter_runtime_command(self, tmp_path, monkeypatch):
        runtime = ContainerRuntime("__fake_docker__")
        cmd = runtime.converter_cmd(name="vinodeck-converter-id", image="conv:1",
                                    job_dir=str(tmp_path / "job"), staging_dir=str(tmp_path / "stage"),
                                    cache_dir=str(tmp_path / "cache"),
                                    source_volume=(str(tmp_path / "src"), "/input", "ro,z"))
        joined = " ".join(cmd)
        assert "--network none" in joined
        assert f"{tmp_path / 'job'}:/job:z" in joined
        assert f"{tmp_path / 'stage'}:/output:z" in joined
        assert f"{tmp_path / 'cache'}:/cache:z" in joined
        assert f"{tmp_path / 'src'}:/input:ro,z" in joined
        assert "vinodeck.role=convert" in joined
        assert "--user" in cmd
        assert "HF_TOKEN" not in joined

        monkeypatch.delenv("HF_TOKEN", raising=False)
        hf_cmd = runtime.converter_cmd(name="n", image="conv:1", job_dir=str(tmp_path / "job"),
                                       staging_dir=str(tmp_path / "stage"),
                                       cache_dir=str(tmp_path / "cache"), source_volume=None)
        assert "--network none" not in " ".join(hf_cmd)
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        hf_cmd = runtime.converter_cmd(name="n", image="conv:1", job_dir=str(tmp_path / "job"),
                                       staging_dir=str(tmp_path / "stage"),
                                       cache_dir=str(tmp_path / "cache"), source_volume=None)
        joined = " ".join(hf_cmd)
        assert "-e HF_TOKEN" in joined and "hf_secret" not in joined

    def test_settings_converter_image_defaults_and_override(self):
        settings = Settings()
        assert settings.converter_image == config.DEFAULT_CONVERTER_IMAGE
        assert settings.converter_image.startswith("ghcr.io/black-core-sec/vinodeck-converter:")
        settings.converter_image = "  "
        settings.normalize()
        assert settings.converter_image == config.DEFAULT_CONVERTER_IMAGE
        settings.converter_image = " registry.example/conv:local "
        settings.save()
        assert Settings.load().converter_image == "registry.example/conv:local"

    def test_converter_image_follows_app_version(self, tmp_path):
        state = tmp_path / "state.json"
        state.write_text(json.dumps({
            "converter_image": "ghcr.io/black-core-sec/vinodeck-converter:1.5.0",
        }), encoding="utf-8")
        loaded = Settings.load(state)
        assert loaded.converter_image == config.DEFAULT_CONVERTER_IMAGE
        loaded.save(state)
        assert json.loads(state.read_text(encoding="utf-8"))["converter_image"] == ""
        # The latest tag and custom images are explicit choices and stay saved.
        for image in (f"{config.CONVERTER_IMAGE_REPOSITORY}:latest", "registry.example/conv:local"):
            state.write_text(json.dumps({"converter_image": image}), encoding="utf-8")
            assert Settings.load(state).converter_image == image


class TestRunConversion:
    def _job(self, tmp_path):
        source = _make_folder(tmp_path, "source")
        models = tmp_path / "models"
        job = conv.create_job(conv.make_plan(conv.parse_source(str(source))), models, job_id="job-run")
        return job, models

    def test_success_publishes_atomically_and_parses_events(self, tmp_path):
        job, models = self._job(tmp_path)
        task = FakeTask(
            lines=[
                "@@VINODECK@@ {\"type\":\"stage\",\"message\":\"Converting source\"}",
                "@@VINODECK@@ {\"type\":\"progress\",\"percent\":40}",
                "@@VINODECK@@ {\"type\":\"log\",\"level\":\"warn\",\"message\":\"careful\"}",
                "optimum-cli noise",
            ],
            write_result={"ok": True, "files": ["openvino_model.xml"]},
        )
        runtime = FakeConverterRuntime()
        result = conv.run_conversion(task, runtime, Settings(), job)
        assert result.status == "done" and result.error == ""
        target = models / job.destination
        assert (target / "openvino_model.xml").is_file()
        assert not conv.staging_root(str(models), job.id).exists()
        assert 40 in task.progress and task.progress[-1] == 100
        assert ("careful", "warn") in task.messages
        assert any("Converting source" in text and level == "info" for text, level in task.messages)
        assert runtime.converter_calls and runtime.converter_calls[0]["source_volume"]
        assert runtime.converter_calls[0]["name"] == f"{config.CONVERTER_CONTAINER_PREFIX}-{job.id}"
        assert conv.load_job(job.id).status == "done"
        log_text = conv.job_log_file(job.id).read_text(encoding="utf-8")
        assert "$ " in log_text and "done: OpenVINO/source-ov" in log_text

    def test_failure_cleans_staging_and_records_error(self, tmp_path):
        job, models = self._job(tmp_path)
        task = FakeTask(write_result={"ok": False, "error": "unsupported architecture", "code": "bad"})
        with pytest.raises(conv.ConversionError, match="unsupported architecture"):
            conv.run_conversion(task, FakeConverterRuntime(), Settings(), job)
        stored = conv.load_job(job.id)
        assert stored.status == "failed" and stored.error == "unsupported architecture"
        assert not (models / job.destination).exists()
        assert not conv.staging_root(str(models), job.id).exists()

    def test_nonzero_exit_without_result_uses_tail(self, tmp_path):
        job, _models = self._job(tmp_path)
        task = FakeTask(lines=["some failure line"], rc=1, xml=False)
        with pytest.raises(conv.ConversionError, match="some failure line"):
            conv.run_conversion(task, FakeConverterRuntime(), Settings(), job)
        assert conv.load_job(job.id).status == "failed"

    def test_cancel_marks_job_and_cleans_staging(self, tmp_path):
        job, models = self._job(tmp_path)
        task = FakeTask(cancel=True, xml=False)
        with pytest.raises(conv.ConversionError, match="Cancelled"):
            conv.run_conversion(task, FakeConverterRuntime(), Settings(), job)
        stored = conv.load_job(job.id)
        assert stored.status == "cancelled" and stored.error == "Cancelled"
        assert not conv.staging_root(str(models), job.id).exists()
        assert not (models / job.destination).exists()

    def test_existing_target_is_never_overwritten(self, tmp_path):
        job, models = self._job(tmp_path)
        target = models / job.destination
        target.mkdir(parents=True)
        task = FakeTask(write_result={"ok": True}, xml=False)
        with pytest.raises(conv.ConversionError, match="already exists"):
            conv.run_conversion(task, FakeConverterRuntime(), Settings(), job)
        assert list(target.iterdir()) == []


# --------------------------------------------------------------------------- wrapper helpers
class TestWrapper:
    def test_build_optimum_command(self, wrapper, monkeypatch):
        monkeypatch.setattr(wrapper.shutil, "which", lambda _name: None)
        cmd = wrapper.build_optimum_command("/input/model", Path("/output/model"), "", "int4")
        assert cmd[:5] == ["optimum-cli", "export", "openvino", "--model", "/input/model"]
        assert "--task" not in cmd and "--weight-format" in cmd
        assert cmd[-1] == "/output/model"

        cmd = wrapper.build_optimum_command("/input/model", Path("/output/model"), "",
                                             "int8", 64, 0.5, is_gguf=True)
        assert cmd[cmd.index("--task") + 1] == "text-generation-with-past"
        assert cmd[cmd.index("--weight-format") + 1] == "int8"
        assert cmd[cmd.index("--group-size") + 1] == "64"
        assert cmd[cmd.index("--ratio") + 1] == "0.5"

    def test_inspect_gguf_rejects_unsupported_or_incomplete(self, wrapper, tmp_path, monkeypatch):
        class Field:
            def __init__(self, value):
                self.value = value

            def contents(self):
                return self.value

        def fake_reader(fields):
            class Reader:
                def __init__(self, _path):
                    self.fields = {name: Field(value) for name, value in fields.items()}
            return Reader

        path = tmp_path / "model.gguf"
        path.write_bytes(b"GGUF")

        def inspect(fields):
            monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=fake_reader(fields)))
            result_path = tmp_path / "result.json"
            result_path.unlink(missing_ok=True)
            outcome = wrapper.inspect_gguf(path, result_path)
            return outcome, result_path

        outcome, result = inspect({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a"]})
        assert outcome == 1 and "general.architecture" in json.loads(result.read_text())["error"]
        outcome, result = inspect({"general.architecture": "llava",
                                   "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a"]})
        assert outcome == 1 and "multimodal/VLM" in json.loads(result.read_text())["error"]
        outcome, result = inspect({"general.architecture": "unknown_arch"})
        assert outcome == 1 and "Unsupported GGUF architecture" in json.loads(result.read_text())["error"]
        outcome, result = inspect({"general.architecture": "llama"})
        assert outcome == 1 and "missing tokenizer metadata" in json.loads(result.read_text())["error"]
        outcome, result = inspect({"general.architecture": "llama", "tokenizer.ggml.model": "sentencepiece",
                                   "tokenizer.ggml.tokens": ["a"]})
        assert outcome == 1 and "Unsupported GGUF tokenizer type" in json.loads(result.read_text())["error"]
        outcome, _ = inspect({"general.architecture": "llama", "tokenizer.ggml.model": "gpt2",
                              "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": ["a"]})
        assert outcome == {"architecture": "llama", "tokenizer_type": "gpt2", "pre_tokenizer_type": "qwen2"}

    def test_patch_gguf_tokenizer(self, wrapper, monkeypatch):
        def make(kind, *args, **kwargs):
            return SimpleNamespace(type=kind, args=args, kwargs=kwargs)

        fake_decoders = SimpleNamespace(
            ByteLevel=lambda **kwargs: make("ByteLevel", **kwargs),
            Sequence=lambda items: make("Sequence", items),
        )
        fake_pre = SimpleNamespace(
            Split=lambda regex, behavior=None: make("Split", regex, behavior=behavior),
            ByteLevel=lambda **kwargs: make("ByteLevel", **kwargs),
            Sequence=lambda items: make("PreSequence", items),
        )
        monkeypatch.setitem(sys.modules, "tokenizers",
                            SimpleNamespace(Regex=lambda pattern: ("Regex", pattern),
                                            decoders=fake_decoders, pre_tokenizers=fake_pre))

        class Backend:
            decoder = "old"
            pre_tokenizer = "old"

        tokenizer = SimpleNamespace(backend_tokenizer=Backend())
        wrapper.patch_gguf_tokenizer(tokenizer, {"tokenizer_type": "llama"})
        assert tokenizer.backend_tokenizer.decoder == "old"

        wrapper.patch_gguf_tokenizer(tokenizer, {"tokenizer_type": "gpt2", "pre_tokenizer_type": "qwen2"})
        backend = tokenizer.backend_tokenizer
        assert backend.decoder.type == "ByteLevel"
        assert backend.pre_tokenizer.type == "PreSequence"
        split = backend.pre_tokenizer.args[0][0]
        assert split.type == "Split" and split.args[0][1] == wrapper.GGUF_PRE_TOKENIZER_SPLITS["qwen2"]

        tokenizer2 = SimpleNamespace(backend_tokenizer=Backend())
        wrapper.patch_gguf_tokenizer(tokenizer2, {"tokenizer_type": "gpt2", "pre_tokenizer_type": "unknown"})
        assert tokenizer2.backend_tokenizer.pre_tokenizer == "old"
        assert tokenizer2.backend_tokenizer.decoder.type == "ByteLevel"

    def test_validate_output_and_metadata(self, wrapper, tmp_path, capsys):
        output = tmp_path / "out"
        result_path = tmp_path / "result.json"
        assert wrapper.validate_output(output, result_path) == 1
        assert "without creating the output folder" in json.loads(result_path.read_text())["error"]
        output.mkdir()
        assert wrapper.validate_output(output, result_path) == 1
        (output / "model.xml").write_text("<net/>", encoding="utf-8")
        (output / "model.bin").write_bytes(b"0")
        assert wrapper.validate_output(output, result_path) == 0
        wrapper.write_metadata(output, {"source": {"kind": "local_dir"}, "task": "", "weight_format": "int4"},
                               {"architecture": "llama"}, task="text-generation-with-past")
        metadata = json.loads((output / "vinodeck_conversion.json").read_text())
        assert metadata["task"] == "text-generation-with-past"
        assert metadata["gguf"] == {"architecture": "llama"}
        assert metadata["weight_format"] == "int4"
        captured = capsys.readouterr()
        assert "@@VINODECK@@" not in captured.err

    def test_validate_output_tokenizer_requirements(self, wrapper, tmp_path):
        output = tmp_path / "out"
        output.mkdir()
        result = tmp_path / "result.json"
        (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        (output / "openvino_model.bin").write_bytes(b"0")

        assert wrapper.validate_output(output, result, task="text-generation-with-past") == 1
        assert json.loads(result.read_text())["code"] == "missing_tokenizer"
        (output / "openvino_tokenizer.xml").write_text("<tok/>", encoding="utf-8")
        (output / "openvino_tokenizer.bin").write_bytes(b"0")
        assert wrapper.validate_output(output, result, task="text-generation-with-past") == 1
        assert json.loads(result.read_text())["code"] == "missing_detokenizer"
        (output / "openvino_detokenizer.xml").write_text("<detok/>", encoding="utf-8")
        (output / "openvino_detokenizer.bin").write_bytes(b"0")
        assert wrapper.validate_output(output, result, task="text-generation-with-past") == 0
        assert wrapper.validate_output(output, result, task="feature-extraction") == 0

    def test_validate_output_auto_detection_and_nested_irs(self, wrapper, tmp_path):
        result = tmp_path / "result.json"
        output = tmp_path / "out"
        output.mkdir()
        (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        (output / "openvino_model.bin").write_bytes(b"0")

        generative = tmp_path / "generative"
        generative.mkdir()
        (generative / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}', encoding="utf-8")
        (generative / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        assert wrapper.validate_output(output, result, source_dir=generative) == 1
        assert json.loads(result.read_text())["code"] == "missing_tokenizer"
        # Diffusers pipelines keep tokenizer IRs in a subfolder.
        nested = output / "tokenizer"
        nested.mkdir()
        (nested / "openvino_tokenizer.xml").write_text("<tok/>", encoding="utf-8")
        (nested / "openvino_tokenizer.bin").write_bytes(b"0")
        assert wrapper.validate_output(output, result, source_dir=generative) == 1
        assert json.loads(result.read_text())["code"] == "missing_detokenizer"
        (output / "openvino_detokenizer.xml").write_text("<detok/>", encoding="utf-8")
        (output / "openvino_detokenizer.bin").write_bytes(b"0")
        assert wrapper.validate_output(output, result, source_dir=generative) == 0

        # Tokenizer-only tasks (embeddings) do not require a detokenizer.
        embed = tmp_path / "embed"
        embed.mkdir()
        (embed / "config.json").write_text('{"architectures": ["BertModel"]}', encoding="utf-8")
        (embed / "tokenizer.json").write_text("{}", encoding="utf-8")
        embed_out = tmp_path / "embed-out"
        embed_out.mkdir()
        (embed_out / "model.xml").write_text("<net/>", encoding="utf-8")
        (embed_out / "model.bin").write_bytes(b"0")
        assert wrapper.validate_output(embed_out, result, source_dir=embed) == 1
        (embed_out / "openvino_tokenizer.xml").write_text("<tok/>", encoding="utf-8")
        (embed_out / "openvino_tokenizer.bin").write_bytes(b"0")
        assert wrapper.validate_output(embed_out, result, source_dir=embed) == 0

        # Diffusers metadata identifies the tokenizer component.
        diffusers = tmp_path / "diffusers"
        diffusers.mkdir()
        (diffusers / "model_index.json").write_text('{"tokenizer": ["transformers", "CLIPTokenizer"]}',
                                                    encoding="utf-8")
        diff_out = tmp_path / "diff-out"
        (diff_out / "tokenizer").mkdir(parents=True)
        (diff_out / "unet.xml").write_text("<net/>", encoding="utf-8")
        (diff_out / "unet.bin").write_bytes(b"0")
        assert wrapper.validate_output(diff_out, result, source_dir=diffusers) == 1
        (diff_out / "tokenizer" / "openvino_tokenizer.xml").write_text("<tok/>", encoding="utf-8")
        (diff_out / "tokenizer" / "openvino_tokenizer.bin").write_bytes(b"0")
        assert wrapper.validate_output(diff_out, result, source_dir=diffusers) == 0

        # Sources without tokenizer assets only need model IR files.
        plain = tmp_path / "plain"
        plain.mkdir()
        (plain / "config.json").write_text('{"architectures": ["ImageClassificationModel"]}', encoding="utf-8")
        plain_out = tmp_path / "plain-out"
        plain_out.mkdir()
        (plain_out / "model.xml").write_text("<net/>", encoding="utf-8")
        (plain_out / "model.bin").write_bytes(b"0")
        assert wrapper.validate_output(plain_out, result, source_dir=plain) == 0

    def test_validate_weight_safety(self, wrapper, tmp_path):
        model = tmp_path / "model"
        model.mkdir()
        result = tmp_path / "result.json"
        (model / "pytorch_model.bin").write_bytes(b"x")
        assert wrapper.validate_weight_safety(model, result) == 1
        assert json.loads(result.read_text())["code"] == "pickle_weights"
        assert wrapper.validate_weight_safety(model, result, allow_pickle=True) == 0
        (model / "model.safetensors").write_bytes(b"x")
        assert wrapper.validate_weight_safety(model, result) == 0
        sub = model / "unet"
        sub.mkdir()
        (sub / "diffusion_pytorch_model.bin").write_bytes(b"x")
        assert wrapper.validate_weight_safety(model, result) == 1
        assert "unet" in json.loads(result.read_text())["error"]
        (model / "training_args.bin").write_bytes(b"x")
        (model / "pytorch_model.bin").unlink()
        assert wrapper.validate_weight_safety(model, result) == 1  # unet is still unsafe

    def test_run_local_model_missing_tokenizer_fails(self, wrapper, tmp_path, monkeypatch):
        source = _make_folder(tmp_path, "input")
        work = tmp_path / "work"
        work.mkdir()
        request = {
            "source": {"kind": "local_dir", "path": str(source)},
            "task": "feature-extraction", "weight_format": "int4",
            "output_dir": str(work / "model"), "cache_dir": str(work / "cache"),
            "result_path": str(work / "result.json"),
        }
        request_path = work / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")

        def fake_optimum(cmd, result_path):
            output = Path(cmd[-1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
            (output / "openvino_model.bin").write_bytes(b"0")
            return 0

        monkeypatch.setattr(wrapper, "run_optimum", fake_optimum)
        assert wrapper.run(request_path) == 1
        failure = json.loads((work / "result.json").read_text())
        assert failure["code"] == "missing_tokenizer"
        assert "openvino_tokenizer.xml" in failure["error"]

    def test_run_pickle_guard_and_allow_flag(self, wrapper, tmp_path, monkeypatch):
        source = _make_folder(tmp_path, "input")
        (source / "pytorch_model.bin").write_bytes(b"x")
        work = tmp_path / "work"
        work.mkdir()
        request = {
            "source": {"kind": "local_dir", "path": str(source)},
            "task": "feature-extraction", "weight_format": "int4",
            "output_dir": str(work / "model"), "cache_dir": str(work / "cache"),
            "result_path": str(work / "result.json"),
        }
        request_path = work / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        calls: list[list[str]] = []

        def fake_optimum(cmd, result_path):
            calls.append(list(cmd))
            output = Path(cmd[-1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
            (output / "openvino_model.bin").write_bytes(b"0")
            (output / "openvino_tokenizer.xml").write_text("<tok/>", encoding="utf-8")
            (output / "openvino_tokenizer.bin").write_bytes(b"0")
            return 0

        monkeypatch.setattr(wrapper, "run_optimum", fake_optimum)
        assert wrapper.run(request_path) == 1
        assert json.loads((work / "result.json").read_text())["code"] == "pickle_weights"
        assert calls == []

        request["allow_pickle"] = True
        request_path.write_text(json.dumps(request), encoding="utf-8")
        assert wrapper.run(request_path) == 0
        assert len(calls) == 1

    def test_run_local_model_success(self, wrapper, tmp_path, monkeypatch):
        source = _make_folder(tmp_path, "input")
        work = tmp_path / "work"
        work.mkdir()
        request = {
            "source": {"kind": "local_dir", "path": str(source)},
            "task": "feature-extraction", "weight_format": "int8", "group_size": 0, "ratio": 0.0,
            "output_dir": str(work / "model"), "cache_dir": str(work / "cache"),
            "result_path": str(work / "result.json"),
        }
        request_path = work / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")

        def fake_optimum(cmd, result_path):
            assert "--task" in cmd and "feature-extraction" in cmd
            output = Path(cmd[-1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
            (output / "openvino_model.bin").write_bytes(b"0")
            (output / "openvino_tokenizer.xml").write_text("<tok/>", encoding="utf-8")
            (output / "openvino_tokenizer.bin").write_bytes(b"0")
            return 0

        monkeypatch.setattr(wrapper, "run_optimum", fake_optimum)
        assert wrapper.run(request_path) == 0
        result = json.loads((work / "result.json").read_text())
        assert result["ok"] and result["kind"] == "hf_model"
        assert "openvino_model.xml" in result["files"]
        metadata = json.loads((work / "model" / "vinodeck_conversion.json").read_text())
        assert metadata["task"] == "feature-extraction" and metadata["gguf"] == {}

    def test_run_local_gguf_pipeline_and_warning(self, wrapper, tmp_path, monkeypatch):
        source = tmp_path / "input"
        source.mkdir()
        gguf = source / "model.gguf"
        gguf.write_bytes(b"GGUF" + b"\x00" * 32)
        work = tmp_path / "work"
        work.mkdir()
        request = {
            "source": {"kind": "local_file", "path": str(gguf)},
            "task": "", "weight_format": "int4", "group_size": 128, "ratio": 0.5,
            "output_dir": str(work / "model"), "cache_dir": str(work / "cache"),
            "result_path": str(work / "result.json"),
        }
        request_path = work / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        events: list[dict] = []
        monkeypatch.setattr(wrapper, "emit_event", lambda **event: events.append(event))
        monkeypatch.setattr(wrapper, "log", lambda message, level="info": None)
        monkeypatch.setattr(wrapper, "inspect_gguf", lambda path, result: {
            "architecture": "llama", "tokenizer_type": "gpt2", "pre_tokenizer_type": "smollm"})

        def fake_convert(gguf_path, hf_dir, info, result_path):
            assert gguf_path == gguf
            hf_dir.mkdir(parents=True, exist_ok=True)
            (hf_dir / "config.json").write_text("{}", encoding="utf-8")
            return 0

        def fake_optimum(cmd, result_path):
            model_arg = Path(cmd[cmd.index("--model") + 1])
            assert model_arg.name == "gguf-hf" and (model_arg / "config.json").is_file()
            assert cmd[cmd.index("--task") + 1] == "text-generation-with-past"
            assert cmd[cmd.index("--weight-format") + 1] == "int4"
            assert cmd[cmd.index("--group-size") + 1] == "128"
            assert cmd[cmd.index("--ratio") + 1] == "0.5"
            output = Path(cmd[-1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
            (output / "openvino_model.bin").write_bytes(b"0")
            for part in ("tokenizer", "detokenizer"):
                (output / f"openvino_{part}.xml").write_text("<net/>", encoding="utf-8")
                (output / f"openvino_{part}.bin").write_bytes(b"0")
            return 0

        monkeypatch.setattr(wrapper, "convert_gguf_to_hf", fake_convert)
        monkeypatch.setattr(wrapper, "run_optimum", fake_optimum)
        assert wrapper.run(request_path) == 0
        result = json.loads((work / "result.json").read_text())
        assert result["ok"] and result["kind"] == "gguf"
        metadata = json.loads((work / "model" / "vinodeck_conversion.json").read_text())
        assert metadata["task"] == "text-generation-with-past"
        assert metadata["gguf"]["architecture"] == "llama"
        assert not (work / "gguf-hf").exists()
        assert any(event.get("type") == "log" and event.get("level") == "warn"
                   and "re-quantized" in event.get("message", "") for event in events)

        # Unsupported tasks are rejected before dequantization.
        request["task"] = "image-text-to-text"
        request["output_dir"] = str(work / "model2")
        request["result_path"] = str(work / "result2.json")
        request_path.write_text(json.dumps(request), encoding="utf-8")
        assert wrapper.run(request_path) == 1
        failure = json.loads((work / "result2.json").read_text())
        assert failure["code"] == "unsupported_task" and "multimodal/VLM" in failure["error"]

    def test_resolve_hf_sources(self, wrapper, tmp_path, monkeypatch):
        files = ["config.json", "openvino_model.xml", "model-q4.gguf", "model-q8.gguf"]

        class FakeApi:
            def model_info(self, repo_id, revision=None, files_metadata=False):
                return SimpleNamespace(siblings=[SimpleNamespace(rfilename=name) for name in files])

        downloads: list[str] = []

        def fake_file(repo_id, filename, revision, cache_dir):
            downloads.append(filename)
            path = tmp_path / "dl" / Path(filename).name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"GGUF" if filename.endswith(".gguf") else b"{}")
            return path

        def fake_snapshot(repo_id, revision, subfolder, cache_dir):
            target = tmp_path / "snap" / subfolder
            target.mkdir(parents=True)
            (target / "config.json").write_text("{}", encoding="utf-8")
            return target

        monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi,
                                                                             snapshot_download=fake_snapshot,
                                                                             hf_hub_download=fake_file))
        monkeypatch.setattr(wrapper, "hf_download_file", fake_file)
        monkeypatch.setattr(wrapper, "hf_snapshot", fake_snapshot)
        result_path = tmp_path / "result.json"
        resolved = wrapper.resolve_hf_source({"kind": "hf_repo", "repo_id": "org/model"}, str(tmp_path), result_path)
        assert resolved[0] == "hf_model" and resolved[2] is False
        resolved = wrapper.resolve_hf_source({"kind": "hf_file", "repo_id": "org/model",
                                              "filename": "model-q4.gguf"}, str(tmp_path), result_path)
        assert resolved[0] == "gguf" and resolved[2] is True
        resolved = wrapper.resolve_hf_source({"kind": "hf_repo", "repo_id": "org/model",
                                              "file": "model-q8.gguf"}, str(tmp_path), result_path)
        assert resolved[0] == "gguf" and resolved[2] is True
        assert "model-q4.gguf" in downloads and "model-q8.gguf" in downloads

        # Repositories with several GGUFs require an explicit file choice.
        files[:] = ["model-q4.gguf", "model-q8.gguf"]
        assert wrapper.resolve_hf_source({"kind": "hf_repo", "repo_id": "org/model"}, str(tmp_path), result_path) == 1
        failure = json.loads(result_path.read_text())
        assert failure["code"] == "multiple_gguf" and "model-q4.gguf" in failure["error"]
        assert wrapper.resolve_hf_source({"kind": "hf_repo", "repo_id": "org/model",
                                          "file": "missing.gguf"}, str(tmp_path), result_path) == 1
        assert json.loads(result_path.read_text())["code"] == "file_not_found"


def test_conversion_task_cancel_removes_container(qapp, isolated_env):
    from vinodeck.converter_runtime import ConversionTask

    runtime = FakeConverterRuntime()
    task = ConversionTask(lambda _task: None, runtime, "vinodeck-converter-job")
    task.cancel()
    assert task.cancelled()
    assert runtime.removed == ["vinodeck-converter-job"]

def test_converter_requirements_are_pinned():
    req = (ROOT / "containers" / "converter" / "requirements.txt").read_text(encoding="utf-8")
    packages = [line.strip() for line in req.splitlines()
                if line.strip() and not line.strip().startswith("#")]
    assert packages
    for line in packages:
        assert "==" in line or " @ " in line, f"unpinned converter requirement: {line}"
        if line.startswith("torch==") or line.startswith("torchvision=="):
            assert line.endswith("+cpu"), f"torch must be CPU-only: {line}"
    assert any(line.startswith("optimum-intel[openvino]==") for line in packages)
    assert any(line.startswith("openvino==") for line in packages)
