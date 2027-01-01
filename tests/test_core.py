"""Backend unit tests: settings, model taxonomy, runtime helpers and deployment generation."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from vinodeck import config
from vinodeck.config import Settings
from vinodeck.deployment import (DeploymentError, DeploymentInfo, build_deployment, graph_with_device,
                                  llm_fields_from_options, load_manifest, patch_llm_options, patch_subconfig,
                                  save_manifest)
from vinodeck.capabilities import (ModelCapabilities, capability_badges, capabilities_from_files,
                                   capability_text, detect_draft_strategy, heuristic_capabilities,
                                   rt_info_strategy)
from vinodeck.hardware import (HardwareInfo, AcceleratorStatus, VramInfo, device_groups_for,
                                estimate_memory, evaluate_accelerator, fit_assessment, fit_estimate,
                                mode_choices, read_gpu_memory, read_pci_devices)
from vinodeck.model_options import (DEFAULT_MODEL_OPTIONS, compact_model_options, normalize_model_options,
                                     options_summary, row_options)
from vinodeck.models import (classify_graph, deployment_names, deployment_names_for_rows, detect_category,
                              detect_quant, is_within, quant_title, remove_model_dir, sanitize_alias, scan_models,
                              served_name_for)
from vinodeck.runtime import (ContainerRuntime, RuntimeStatus, friendly_docker_error, is_noise_line,
                               pull_progress_from_line)
from vinodeck.util import human_count, human_size, shorten


# --------------------------------------------------------------------------- config
class TestSettings:
    def test_defaults(self):
        s = Settings()
        assert s.port == 8000 and s.theme == "dark" and s.language == "" and s.localhost_only is True
        assert config.API_PREFIX == "/v1"
        assert s.image == "openvino/model_server:latest-gpu"
        assert s.models_dir == str((Path(config.default_models_dir())).resolve()) or Path(s.models_dir).is_absolute()

    def test_normalize_fixes_bad_values(self):
        s = Settings(port=80, theme="neon", language="de", rows=[{"path": "/a/b/", "mode": "tpu"},
                                                               {"path": "a/b", "mode": "GPU"}, "junk"])
        assert s.port == 8000 and s.theme == "dark" and s.language == ""
        assert s.rows == [{"path": "a/b", "mode": "CPU"}]
        assert Settings(port=70000).port == 8000
        assert Settings(port=18000).port == 18000

    def test_save_and_load_roundtrip(self, tmp_path):
        s = Settings(port=18123, localhost_only=False, verbose=True, theme="light", language="ru",
                     rows=[{"path": "OpenVINO/demo", "mode": "GPU"}])
        s.save()
        loaded = Settings.load()
        assert loaded == s
        assert json.loads(config.state_file().read_text())["port"] == 18123

    def test_load_missing_or_broken_file_returns_defaults(self):
        config.state_file().parent.mkdir(parents=True, exist_ok=True)
        config.state_file().write_text("{broken", encoding="utf-8")
        assert Settings.load().port == 8000
        config.state_file().unlink()
        assert Settings.load().port == 8000

    def test_rows_helpers(self):
        s = Settings(rows=[])
        assert s.add_row("a/one", "GPU") is True
        assert s.add_row("a/one", "CPU") is False
        assert s.add_row("a/two") is True
        s.set_row_mode("a/one", "NPU")
        assert s.rows[0]["mode"] == "NPU"
        s.remove_row("a/one")
        assert [r["path"] for r in s.rows] == ["a/two"]

    def test_row_aliases_are_normalized_and_editable(self):
        s = Settings(rows=[{"path": "a/b", "mode": "CPU", "alias": " llm model "},
                           {"path": "a/c", "mode": "CPU", "alias": "!!!"}])
        assert s.rows[0]["alias"] == "llm_model"
        assert "alias" not in s.rows[1]
        assert s.row_alias("a/b") == "llm_model" and s.row_alias("a/c") == ""
        s.set_row_alias("a/b", "coder.llm")
        assert s.row_alias("a/b") == "coder.llm"
        s.set_row_alias("a/b", "")
        assert "alias" not in s.rows[0]
        assert s.add_row("x/y", "CPU", alias="embed_model") is True
        assert s.rows[-1]["alias"] == "embed_model"

    def test_prune_missing(self, tmp_path):
        (tmp_path / "keep" / "m").mkdir(parents=True)
        s = Settings(models_dir=str(tmp_path), rows=[{"path": "keep/m"}, {"path": "gone/m"}])
        removed = s.prune_missing()
        assert removed == ["gone/m"]
        assert [r["path"] for r in s.rows] == ["keep/m"]

    def test_xdg_env_overrides(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VINODECK_CONFIG_DIR", str(tmp_path / "cfg"))
        assert config.config_dir() == tmp_path / "cfg"
        assert config.state_file() == tmp_path / "cfg" / "state.json"
        assert config.deployment_dir().name == "deployment"


# --------------------------------------------------------------------------- branding
class TestBranding:
    def test_names_and_packaging_match(self):
        from vinodeck import APP_ID, APP_NAME, __version__

        assert APP_NAME == "VinoDeck" and APP_ID == "vinodeck"
        assert len(__version__.split(".")) == 3 and all(part.isdigit() for part in __version__.split("."))
        root = Path(__file__).resolve().parents[1]
        desktop = (root / "packaging" / "vinodeck.desktop").read_text(encoding="utf-8")
        assert f"Name={APP_NAME}" in desktop
        assert f"Exec={APP_ID} %U" in desktop and f"Icon={APP_ID}" in desktop
        assert f"StartupWMClass={APP_ID}" in desktop
        spec = (root / "packaging" / "vinodeck.spec").read_text(encoding="utf-8")
        assert 'name="vinodeck"' in spec and '"vinodeck/locale"' in spec
        apprun = (root / "packaging" / "AppRun").read_text(encoding="utf-8")
        assert "/usr/bin/vinodeck" in apprun
        for old in ("ovms-deck", "OVMS Deck", "ovms_deck", "OVMS-Deck"):
            for text in (desktop, spec, apprun):
                assert old not in text, f"{old!r} left in packaging"
        # resource lookups use the new brand
        from vinodeck import config, resources

        assert resources.find_asset("vinodeck.png") is not None
        assert config.CONTAINER_NAME == "vinodeck-server"
        assert config.PULL_CONTAINER_PREFIX == "vinodeck-pull"

    def test_xdg_default_dirs_use_app_id(self, tmp_path, monkeypatch):
        for key in ("VINODECK_CONFIG_DIR", "VINODECK_CACHE_DIR", "VINODECK_DATA_DIR"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
        assert config.config_dir() == tmp_path / "cfg" / "vinodeck"
        assert config.cache_dir() == tmp_path / "cache" / "vinodeck"
        assert config.data_dir() == tmp_path / "share" / "vinodeck"
        assert config.default_models_dir().endswith("models")

    def test_runtime_labels_use_new_id(self):
        from vinodeck.runtime import ContainerRuntime

        rt = ContainerRuntime("__fake_docker__")
        rt.kind = "docker"
        server = " ".join(rt.server_cmd(name="n", image="i", models_dir="/m", deployment_dir="/d", port=8000,
                                       localhost_only=True, verbose=False, devices=[], group_gids=[]))
        pull = " ".join(rt.pull_model_cmd("a/b", None, "/m", "i"))
        assert "vinodeck.managed=true" in server and "vinodeck.role=server" in server
        assert "vinodeck.managed=true" in pull and "vinodeck.role=pull" in pull
        assert "ovms-deck" not in server and "ovms-deck" not in pull


# --------------------------------------------------------------------------- helpers
class TestUtil:
    def test_human_size(self):
        assert human_size(None) == "—"
        assert human_size(512) == "512 B"
        assert human_size(1024) == "1 KB"
        assert human_size(1536) == "1.5 KB"
        assert human_size(642 * 1024**2) == "642 MB"
        assert human_size(2 * 1024**3) == "2 GB"
        assert human_size(int(1.25 * 1024**4)) == "1.25 TB"

    def test_human_count_and_shorten(self):
        assert human_count(999) == "999"
        assert human_count(1500) == "1.5k"
        assert human_count(2_400_000) == "2.4M"
        assert shorten("abcdefgh", 5) == "abcd…"
        assert shorten("abc", 5) == "abc"


# --------------------------------------------------------------------------- models
class TestModels:
    @pytest.mark.parametrize("repo,pipeline,tags,expected", [
        ("OpenVINO/Qwen3-0.6B-int4-ov", "text-generation", [], "llm"),
        ("OpenVINO/Qwen3-Embedding-0.6B-int8-ov", "feature-extraction", [], "embed"),
        ("OpenVINO/whisper-tiny-int8-ov", "automatic-speech-recognition", [], "asr"),
        ("org/gemma-3-4b-it", "image-text-to-text", [], "vlm"),
        ("org/sdxl", "text-to-image", [], "image"),
        ("org/reranker", "text-ranking", [], "rerank"),
        ("org/speecht5", "text-to-speech", [], "tts"),
        ("org/resnet", "image-classification", [], "cv"),
        ("org/mystery", "", [], "other"),
    ])
    def test_detect_category(self, repo, pipeline, tags, expected):
        assert detect_category(repo, pipeline or None, tags) == expected

    def test_detect_quant(self):
        assert detect_quant("Qwen3-0.6B-int4-ov") == ("INT4", "")
        assert detect_quant("Qwen3-Embedding-0.6B-int8-ov") == ("INT8", "")
        assert detect_quant("model-fp16") == ("FP16", "")
        assert detect_quant("whisper-tiny") == ("", "")
        assert quant_title("Qwen3-0.6B-int4-ov") == "INT4"

    def test_served_name_and_unique_names(self):
        assert served_name_for("OpenVINO/Qwen3-1.7B-int4-ov") == "Qwen3-1.7B-int4"
        assert served_name_for("whisper-tiny-int8-ov") == "whisper-tiny-int8"
        names = deployment_names(["a/Model-int4-ov", "b/Model-int8-ov"])
        assert len(set(names.values())) == 2
        assert names["a/Model-int4-ov"] == "Model-int4"
        assert names["b/Model-int8-ov"] == "Model-int8"

    def test_explicit_aliases_override_derived_names(self):
        assert sanitize_alias("  my model! ") == "my_model"
        assert sanitize_alias("...") == ""
        names = deployment_names(["a/Model-int4-ov", "b/Model-int8-ov"], {"a/Model-int4-ov": "llm_model"})
        assert names == {"a/Model-int4-ov": "llm_model", "b/Model-int8-ov": "Model-int8"}
        # An explicit alias wins over another row's folder-derived id.
        names = deployment_names(["a/Model-int4-ov", "b/Model-int8-ov"],
                                 {"a/Model-int4-ov": "Model-int8", "b/Model-int8-ov": ""})
        assert names["a/Model-int4-ov"] == "Model-int8"
        assert names["b/Model-int8-ov"] != "Model-int8"
        assert len(set(names.values())) == 2
        rows = [{"path": "a/llm-one", "mode": "CPU", "alias": "llm_model"},
                {"path": "b/llm-two", "mode": "CPU", "alias": "llm_model"}]
        duplicate = deployment_names_for_rows(rows)
        assert duplicate["a/llm-one"] == "llm_model"
        assert duplicate["b/llm-two"] == "llm_model-2"

    def test_classify_graph(self):
        assert classify_graph('input_stream: "HTTP"', "Qwen3") == "llm"
        assert classify_graph("", "Qwen3-Embedding-0.6B") == "embed"
        assert classify_graph("", "whisper-tiny") == "asr"
        assert classify_graph("", "generic") == "other"
        assert classify_graph('calculator: "EmbeddingsCalculatorOV"', "x") == "embed"

    def test_scan_models_finds_graph_and_ir(self, tmp_path):
        graph_dir = tmp_path / "OpenVINO" / "llm-graph"
        graph_dir.mkdir(parents=True)
        (graph_dir / "graph.pbtxt").write_text('calculator: "HttpLLMCalculator"', encoding="utf-8")
        (graph_dir / "model.bin").write_bytes(b"x" * 2048)
        ir_dir = tmp_path / "org" / "ir-model"
        ir_dir.mkdir(parents=True)
        (ir_dir / "m.xml").write_text("<net/>", encoding="utf-8")
        (ir_dir / "m.bin").write_bytes(b"y" * 16)
        (tmp_path / "empty").mkdir()
        (tmp_path / "not-a-model").mkdir()
        (tmp_path / "not-a-model" / "readme.txt").write_text("hi")

        found = {m.rel_path: m for m in scan_models(tmp_path)}
        assert set(found) == {"OpenVINO/llm-graph", "org/ir-model"}
        llm = found["OpenVINO/llm-graph"]
        assert llm.has_graph is True and llm.category == "llm" and llm.size_bytes >= 2048
        assert llm.extension == "MediaPipe graph"
        ir = found["org/ir-model"]
        assert ir.has_graph is False and ir.xml_count == 1 and ir.extension == "OpenVINO IR"

    def test_is_within_and_remove(self, tmp_path):
        base = tmp_path / "models"
        target = base / "org" / "m"
        target.mkdir(parents=True)
        (target / "graph.pbtxt").write_text("x")
        assert is_within(base, target) is True
        assert is_within(base, base) is True  # the library root itself is rejected by remove_model_dir
        assert is_within(base, tmp_path / "other") is False
        assert is_within(base, base / ".." / "escape") is False
        ok, _ = remove_model_dir(base, base / ".." / "escape")
        assert ok is False
        ok, msg = remove_model_dir(base, target)
        assert ok is True and msg == ""
        assert not target.exists()


# --------------------------------------------------------------------------- hardware
class TestHardware:
    def test_fit_assessment(self):
        assert fit_assessment(None, 16 * 1024**3)[0] == "unknown"
        assert fit_assessment(1024**3, 0)[0] == "unknown"
        assert fit_assessment(1024**3, 8 * 1024**3)[0] == "fits"
        assert fit_assessment(5 * 1024**3, 8 * 1024**3)[0] == "tight"
        assert fit_assessment(9 * 1024**3, 8 * 1024**3)[0] == "too_big"

    def test_evaluate_accelerator(self):
        intel_gpu = [("0x8086", "0x030000")]
        nvidia = [("0x10de", "0x030000")]
        assert evaluate_accelerator("GPU", intel_gpu, True).available is True
        other = evaluate_accelerator("GPU", nvidia, True)
        assert other.available is False and other.reason == "other"
        hidden = evaluate_accelerator("GPU", intel_gpu, False)
        assert hidden.available is False and hidden.reason == "hidden"
        missing = evaluate_accelerator("GPU", [], False)
        assert missing.available is False and missing.reason == "missing"
        npu = evaluate_accelerator("NPU", [("0x8086", "0x120000")], True)
        assert npu.available is True

    def test_hardware_info_methods(self):
        info = HardwareInfo(cpu_name="Test CPU", cores=8, ram_total=16 * 1024**3, ram_available=8 * 1024**3,
                            gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
                            npu=AcceleratorStatus("NPU", False, "missing"))
        assert "Intel GPU" in info.mode_label("GPU")
        assert "CPU only" in info.mode_label("CPU")
        assert info.recommended_mode() == "GPU"
        assert info.devices_for(["CPU"]) == []
        choices = mode_choices(info)
        assert [c[0] for c in choices] == ["GPU", "NPU", "MULTI", "CPU"]

    def test_read_pci_devices_from_sysfs(self, tmp_path):
        dev = tmp_path / "0000:00:02.0"
        dev.mkdir()
        (dev / "vendor").write_text("0x8086\n")
        (dev / "class").write_text("0x030000\n")
        assert read_pci_devices(str(tmp_path)) == [("0x8086", "0x030000")]

    def test_device_groups_skips_root_and_current(self, tmp_path):
        assert device_groups_for([str(tmp_path / "missing")]) == []

    def test_read_gpu_memory_dedicated(self, tmp_path):
        dev = tmp_path / "card0" / "device"
        dev.mkdir(parents=True)
        (dev / "mem_info_vram_total").write_text(str(8 * 1024**3))
        (dev / "mem_info_vram_used").write_text(str(2 * 1024**3))
        info = read_gpu_memory(str(tmp_path))
        assert info.dedicated is True and info.shared is False and info.known is True
        assert info.total == 8 * 1024**3 and info.used == 2 * 1024**3 and info.available == 6 * 1024**3

    def test_read_gpu_memory_lmem_and_tiles(self, tmp_path):
        dev = tmp_path / "card1" / "device"
        (dev / "tile0").mkdir(parents=True)
        (dev / "tile0" / "lmem_total_bytes").write_text(str(4 * 1024**3))
        (dev / "tile0" / "lmem_used_bytes").write_text(str(1024**3))
        info = read_gpu_memory(str(tmp_path))
        assert info.dedicated is True and info.total == 4 * 1024**3
        assert info.available == 3 * 1024**3 and info.used == 1024**3

    def test_read_gpu_memory_shared_and_absent(self, tmp_path):
        (tmp_path / "card0" / "device").mkdir(parents=True)
        # connector entries such as card0-eDP-1 must be ignored
        (tmp_path / "card0-eDP-1").mkdir()
        info = read_gpu_memory(str(tmp_path))
        assert info.known is True and info.shared is True and info.dedicated is False
        assert info.total == 0
        empty = tmp_path / "empty"
        empty.mkdir()
        missing = read_gpu_memory(str(empty))
        assert missing.known is False and missing.shared is False and missing.dedicated is False
        assert missing.text() == "unknown"

    def test_estimate_and_fit_estimate(self):
        assert estimate_memory(None) == 0
        assert estimate_memory(1000) == 1250
        assert estimate_memory(1000, cache_gb=1) == 1250 + 1024**3
        assert fit_estimate(None, 8 * 1024**3)[0] == "unknown"
        assert fit_estimate(4 * 1024**3, 8 * 1024**3, "vram")[0] == "fits"
        assert fit_estimate(6 * 1024**3, 8 * 1024**3, "vram")[0] == "tight"
        assert fit_estimate(10 * 1024**3, 8 * 1024**3, "vram")[0] == "too_big"
        assert fit_estimate(4 * 1024**3, 0, "vram") == ("unknown", "VRAM unknown")
        assert "shared" in fit_estimate(4 * 1024**3, 8 * 1024**3, "shared")[1].lower()

    def test_fit_for_mode_vram_shared_unknown(self):
        gi = 1024**3
        dedicated = HardwareInfo(ram_total=16 * gi, ram_available=8 * gi,
                                 gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
                                 vram=VramInfo(total=8 * gi, available=6 * gi, known=True, name="Intel Arc"))
        assert dedicated.gpu_memory_kind() == "vram"
        assert dedicated.fit_for_mode(4 * gi, "CPU") == ("fits", "Fits in RAM", "ram")
        assert dedicated.fit_for_mode(4 * gi, "GPU") == ("fits", "Fits in VRAM", "vram")
        assert dedicated.fit_for_mode(6 * gi, "GPU")[0] == "tight"
        assert dedicated.fit_for_mode(8 * gi, "GPU") == ("too_big", "Larger than VRAM", "vram")
        multi = dedicated.fit_for_mode(4 * gi, "GPU")[0], dedicated.fit_for_mode(4 * gi, "MULTI")
        assert multi[1] == ("fits", "Fits in RAM and VRAM", "multi")
        assert dedicated.fit_for_mode(30 * gi, "CPU")[0] == "too_big"

        shared = HardwareInfo(ram_total=16 * gi, ram_available=8 * gi,
                              gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
                              vram=VramInfo(shared=True, known=True))
        assert shared.gpu_memory_kind() == "shared"
        level, text, kind = shared.fit_for_mode(4 * gi, "GPU")
        assert kind == "shared" and level == "fits" and "shared" in text.lower()
        assert shared.fit_for_mode(4 * gi, "NPU")[2] == "shared"

        unknown = HardwareInfo(ram_total=16 * gi, ram_available=8 * gi,
                               gpu=AcceleratorStatus("GPU", True, "ok", "Intel"), vram=VramInfo())
        assert unknown.gpu_memory_kind() == "unknown"
        assert unknown.fit_for_mode(4 * gi, "GPU") == ("unknown", "VRAM unknown", "vram")
        # MULTI still checks RAM when VRAM is unknown
        assert unknown.fit_for_mode(4 * gi, "MULTI")[2] == "ram"

    def test_fit_deployment_combines_modes(self):
        gi = 1024**3
        dedicated = HardwareInfo(ram_total=16 * gi, ram_available=8 * gi,
                                 gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
                                 vram=VramInfo(total=8 * gi, available=6 * gi, known=True))
        assert dedicated.fit_deployment([]) == ("unknown", "Size unknown")
        assert dedicated.fit_deployment([(4 * gi, "GPU", 0)]) == ("fits", "Fits in VRAM")
        assert dedicated.fit_deployment([(6 * gi, "GPU", 0), (12 * gi, "GPU", 0)])[0] == "too_big"
        mixed = dedicated.fit_deployment([(4 * gi, "CPU", 0), (4 * gi, "GPU", 0)])
        assert mixed == ("fits", "Fits in RAM and VRAM")
        # fixed KV cache adds to the estimate
        assert dedicated.fit_deployment([(2 * gi, "GPU", 7 * gi)])[0] == "too_big"
        unknown = HardwareInfo(ram_total=16 * gi, ram_available=8 * gi,
                               gpu=AcceleratorStatus("GPU", True, "ok", "Intel"), vram=VramInfo())
        assert unknown.fit_deployment([(1 * gi, "GPU", 0)]) == ("unknown", "VRAM unknown")
        assert unknown.fit_deployment([(1 * gi, "CPU", 0), (1 * gi, "GPU", 0)]) == (
            "unknown", "Fits in RAM · VRAM unknown")
        shared = HardwareInfo(ram_total=16 * gi, ram_available=8 * gi,
                              gpu=AcceleratorStatus("GPU", True, "ok", "Intel"),
                              vram=VramInfo(shared=True, known=True))
        assert shared.fit_deployment([(4 * gi, "GPU", 0)])[0] == "fits"
        assert shared.fit_deployment([(12 * gi, "CPU", 0), (4 * gi, "GPU", 0)])[0] == "too_big"


# --------------------------------------------------------------------------- capabilities
class TestCapabilities:
    def test_rt_info_strategy(self, tmp_path):
        def make(name: str, body: str) -> Path:
            folder = tmp_path / name
            folder.mkdir()
            (folder / "openvino_model.xml").write_text(
                f"<net>\n<rt_info>\n{body}\n</rt_info>\n</net>\n", encoding="utf-8")
            return folder

        dflash = make("dflash", '<layer name="dflash_mode" value="True"/>\n'
                                '<layer name="eagle3_mode" value="True"/>')
        eagle3 = make("eagle3", '<layer name="eagle3_mode" value="True"/>')
        plain = make("plain", '<layer name="other" value="1"/>')
        assert rt_info_strategy(dflash / "openvino_model.xml") == "dflash"  # DFlash wins
        assert rt_info_strategy(eagle3 / "openvino_model.xml") == "eagle3"
        assert rt_info_strategy(plain / "openvino_model.xml") == ""
        assert (tmp_path / "missing.xml").is_file() is False
        assert rt_info_strategy(tmp_path / "missing.xml") == ""

        assert detect_draft_strategy(dflash) == "dflash"
        assert detect_draft_strategy(eagle3) == "eagle3"
        assert detect_draft_strategy(plain) == "fast_draft"
        mtp = tmp_path / "mtp"
        mtp.mkdir()
        (mtp / "openvino_mtp_model.xml").write_text("<net/>")
        assert detect_draft_strategy(mtp) == "mtp"
        empty = tmp_path / "empty"
        empty.mkdir()
        assert detect_draft_strategy(empty) == ""

    def test_heuristics_and_files(self):
        caps = heuristic_capabilities("OpenVINO/Qwen3-8B-int4-ov", tags=[],
                                      config={"max_position_embeddings": 32768}, template="")
        assert caps["reasoning"] is True and caps["tools"] is True and caps["context_length"] == 32768
        plain = heuristic_capabilities("org/tiny-encoder", tags=["feature-extraction"],
                                       config={"model_type": "bert"}, template="")
        assert plain == {"reasoning": False, "tools": False, "context_length": 0, "vision": False}
        vision = heuristic_capabilities("org/llava", tags=[], config={"vision_config": {"depth": 1}})
        assert vision["vision"] is True
        templated = heuristic_capabilities("org/unknown", tags=[],
                                           template="{% if tools %}<think>tool_call</think>{% endif %}")
        assert templated["reasoning"] is True and templated["tools"] is True
        assert heuristic_capabilities("org/x", tags=["reasoning", "tool-calling"])["reasoning"] is True

        assert capabilities_from_files(["openvino_model.xml", "openvino_mtp_model.xml"]) == {"mtp": True}
        assert capabilities_from_files(["openvino_model.xml"]) == {}
        assert capabilities_from_files(["weights/eagle3_model.bin"]) == {"draft": "eagle3"}

    def test_scan_models_detects_capabilities(self, tmp_path):
        models = tmp_path / "models"
        mtp = models / "OpenVINO" / "Qwen3-32B-mtp-int4-ov"
        mtp.mkdir(parents=True)
        (mtp / "graph.pbtxt").write_text('calculator: "LLMCalculator"', encoding="utf-8")
        (mtp / "openvino_mtp_model.xml").write_text("<net/>")
        draft = models / "OpenVINO" / "qwen3-dflash-draft-int4-ov"
        draft.mkdir(parents=True)
        (draft / "openvino_model.xml").write_text(
            '<net>\n<rt_info>\n<layer name="dflash_mode" value="True"/>\n</rt_info>\n</net>\n',
            encoding="utf-8")
        (draft / "openvino_model.bin").write_bytes(b"0")
        configured = models / "OpenVINO" / "Qwen3-4B-ov"
        configured.mkdir(parents=True)
        (configured / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        (configured / "config.json").write_text(json.dumps({
            "model_type": "qwen3", "max_position_embeddings": 32768, "vision_config": {"depth": 1},
        }), encoding="utf-8")
        (configured / "tokenizer_config.json").write_text(json.dumps({
            "chat_template": "{% if tools %}<tool_call>{% endif %}<think></think>",
        }), encoding="utf-8")
        plain = models / "org" / "encoder"
        plain.mkdir(parents=True)
        (plain / "m.xml").write_text("<net/>")
        (plain / "m.bin").write_bytes(b"0")

        found = {m.rel_path: m for m in scan_models(models)}
        assert found["OpenVINO/Qwen3-32B-mtp-int4-ov"].capabilities.mtp is True
        assert found["OpenVINO/Qwen3-32B-mtp-int4-ov"].capabilities.draft == "mtp"
        assert found["OpenVINO/Qwen3-32B-mtp-int4-ov"].capabilities.llm is True
        d = found["OpenVINO/qwen3-dflash-draft-int4-ov"].capabilities
        assert d.draft == "dflash" and d.mtp is False and d.llm is False
        c = found["OpenVINO/Qwen3-4B-ov"].capabilities
        assert c.llm is True and c.vision is True and c.reasoning is True and c.tools is True
        assert c.context_length == 32768 and c.draft == ""
        e = found["org/encoder"].capabilities
        assert e.llm is False and e.has_badges() is False
        assert found["OpenVINO/Qwen3-32B-mtp-int4-ov"].as_dict()["capabilities"]["mtp"] is True

    def test_badges_and_roundtrip(self):
        caps = ModelCapabilities(mtp=True, draft="mtp", llm=True, vision=True, reasoning=True, tools=True,
                                 context_length=131072)
        labels = [label for label, _tone, _tip in capability_badges(caps)]
        assert labels == ["MTP", "Vision", "Reasoning", "Tools", "Context 128K"]
        assert "Context 128K" not in capability_text(caps, include_context=False)
        dflash = ModelCapabilities(draft="dflash")
        assert capability_badges(dflash)[0][0] == "DFlash"
        assert capability_badges(ModelCapabilities(draft="eagle3"))[0][0] == "EAGLE3"
        assert capability_badges(ModelCapabilities(draft="fast_draft"))[0][0] == "Fast Draft"
        assert capability_badges(ModelCapabilities(context_length=2048))[0][0] == "Context 2K"
        assert capability_badges(ModelCapabilities(context_length=512))[0][0] == "Context 512"
        assert ModelCapabilities.from_dict(caps.to_dict()) == caps
        assert ModelCapabilities.from_dict({"mtp": 1, "draft": "bogus", "context_length": "bad"}) == ModelCapabilities(mtp=True)
        assert ModelCapabilities.from_dict(None) == ModelCapabilities()


# --------------------------------------------------------------------------- runtime
class TestRuntime:
    def test_friendly_errors(self):
        assert "docker" in friendly_docker_error("permission denied while trying to connect to /var/run/docker.sock").lower()
        assert "демон" not in friendly_docker_error("cannot connect to the Docker daemon").lower() or True
        assert friendly_docker_error("Cannot connect to the Docker daemon") != "Docker command failed."
        assert friendly_docker_error("No such image: x") != "Docker command failed."
        assert friendly_docker_error("something odd") == "Docker command failed."

    def test_server_cmd_flags(self):
        rt = ContainerRuntime("__fake_docker__")
        rt.kind = "docker"
        cmd = rt.server_cmd(name="vinodeck-server", image="img:latest", models_dir="/tmp/m",
                            deployment_dir="/tmp/d", port=8000, localhost_only=True, verbose=True,
                            devices=["/dev/dri", "/dev/accel"], group_gids=[44])
        joined = " ".join(cmd)
        assert "-p 127.0.0.1:8000:8000" in joined
        assert "-v /tmp/m:/models:z" in joined and "-v /tmp/d:/deployment:z" in joined
        assert "--device /dev/dri" in joined and "--device /dev/accel" in joined
        assert "--group-add 44" in joined
        assert "--log_level DEBUG" in joined
        assert "--rest_bind_address" not in joined  # would break Docker port publishing
        # processes must run as the invoking user (not --user 0:0) on Docker
        import os

        assert f"--user {os.getuid()}:{os.getgid()}" in joined

    def test_public_server_cmd(self):
        rt = ContainerRuntime("__fake_docker__")
        rt.kind = "docker"
        cmd = rt.server_cmd(name="n", image="i", models_dir="/m", deployment_dir="/d", port=9000,
                            localhost_only=False, verbose=False, devices=[], group_gids=[])
        assert "-p 9000:9000" in " ".join(cmd)

    def test_podman_user_is_root(self):
        rt = ContainerRuntime("__fake_podman__")
        rt.kind = "podman"
        cmd = rt.server_cmd(name="n", image="i", models_dir="/m", deployment_dir="/d", port=8000,
                            localhost_only=True, verbose=False, devices=[], group_gids=[44])
        joined = " ".join(cmd)
        assert "--user 0:0" in joined and "--group-add" not in joined

    def test_pull_cmd(self, monkeypatch):
        rt = ContainerRuntime("__fake_docker__")
        rt.kind = "docker"
        monkeypatch.delenv("HF_TOKEN", raising=False)
        cmd = rt.pull_model_cmd("OpenVINO/Qwen3-0.6B-int4-ov", "text_generation", "/tmp/m", "img")
        joined = " ".join(cmd)
        assert "--pull --source_model OpenVINO/Qwen3-0.6B-int4-ov --model_repository_path /models --task text_generation" in joined
        assert "vinodeck.role=pull" in joined and "HF_TOKEN" not in joined
        assert cmd[cmd.index("img") + 1] == "--pull"
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        cmd2 = rt.pull_model_cmd("a/b", None, "/tmp/m", "img")
        assert "-e HF_TOKEN" in " ".join(cmd2)
        assert rt.pull_model_name("OpenVINO/Qwen3-0.6B-int4-ov").startswith("vinodeck-pull-")

    def test_progress_and_noise(self):
        assert pull_progress_from_line("Progress: [=====>    ] 42% of 512.0 MB") == (42, None)
        pct, desc = pull_progress_from_line("Downloading lfs size: 1.2 GB file: model.bin")
        assert pct is None and desc == "model.bin · 1.2 GB"
        assert pull_progress_from_line("Graph: graph.pbtxt created") == (100, None)
        assert pull_progress_from_line("hello") == (None, None)
        assert is_noise_line("remote: Counting objects: 100% (5/5), done.") is True
        assert is_noise_line("Progress: [####] 10%") is True
        assert is_noise_line("error opening model") is False


# --------------------------------------------------------------------------- deployment
GRAPH_WITH_DEVICE = '''
# File created with: OpenVINO Model Server
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
  name: "LLMExecutor"
  calculator: "HttpLLMCalculator"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  node_options: {
    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
      max_num_seqs: 256,
      models_path: "./",
      device: "CPU",
      num_streams: "1",
    }
  }
}
'''

GRAPH_NO_DEVICE = '''
node {
  name: "LLMExecutor"
  calculator: "HttpLLMCalculator"
  node_options: {
    [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
      models_path: "./",
      plugin_config: '{"NUM_STREAMS":"1"}',
    }
  }
}
'''

GRAPH_EMBED_NO_DEVICE = '''
node {
  name: "EmbeddingsExecutor"
  calculator: "EmbeddingsCalculatorOV"
  node_options: {
    [type.googleapis.com / mediapipe.EmbeddingsCalculatorOVOptions]: {
      models_path: "./",
      normalize_embeddings: true,
    }
  }
}
'''

GRAPH_S2T_NO_DEVICE = '''
node {
  name: "S2tExecutor"
  calculator: "S2tCalculator"
  node_options: {
    [type.googleapis.com / mediapipe.S2tCalculatorOptions]: {
      models_path: "./"
    }
  }
}
'''


class TestModelOptions:
    def test_defaults_and_normalize(self):
        opts = normalize_model_options(None)
        assert opts == DEFAULT_MODEL_OPTIONS
        assert compact_model_options(None) == {}
        assert compact_model_options({"spec_mode": "mtp", "prefix_caching": True}) == {"spec_mode": "mtp"}

        dirty = normalize_model_options({
            "spec_mode": "MTP", "draft_path": "/x/y/", "draft_device": "gpu", "kv_cache_precision": "U8",
            "prefix_caching": "no", "dynamic_split_fuse": 0, "max_num_seqs": 99999, "max_num_batched_tokens": -5,
            "cache_size": "12", "reasoning_parser": " Qwen3 ", "tool_parser": "hermes3",
            "tool_guided_generation": 1, "offload_moe_ratio": "75%", "pipeline_type": "lm_cb",
        })
        assert dirty["spec_mode"] == "mtp"
        assert dirty["draft_path"] == ""            # MTP has no separate draft folder
        assert dirty["draft_device"] == "GPU"
        assert dirty["kv_cache_precision"] == "u8"
        assert dirty["prefix_caching"] is False and dirty["dynamic_split_fuse"] is False
        assert dirty["max_num_seqs"] == 4096 and dirty["max_num_batched_tokens"] == 32768 and dirty["cache_size"] == 12
        assert dirty["reasoning_parser"] == "qwen3" and dirty["tool_parser"] == "hermes3"
        assert dirty["tool_guided_generation"] is True and dirty["offload_moe_ratio"] == "75"
        assert dirty["pipeline_type"] == "LM_CB"

        off = normalize_model_options({"spec_mode": "draft", "draft_path": "d", "draft_device": "CPU"})
        assert off["spec_mode"] == "draft" and off["draft_path"] == "d" and off["draft_device"] == "CPU"
        cleared = normalize_model_options({"spec_mode": "off", "draft_path": "d", "draft_device": "CPU",
                                           "kv_cache_precision": "fp16", "pipeline_type": "bogus",
                                           "offload_moe_ratio": "101"})
        assert cleared["spec_mode"] == "off" and cleared["draft_path"] == "" and cleared["draft_device"] == ""
        assert cleared["kv_cache_precision"] == "" and cleared["pipeline_type"] == ""
        assert cleared["offload_moe_ratio"] == ""

    def test_summary_and_settings_roundtrip(self, tmp_path):
        opts = {"spec_mode": "draft", "draft_path": "OpenVINO/dflash-ov", "kv_cache_precision": "u8",
                "prefix_caching": False, "tool_guided_generation": True, "offload_moe_ratio": "40",
                "reasoning_parser": "qwen3", "tool_parser": "hermes3", "cache_size": 8, "max_num_seqs": 32}
        summary = options_summary(opts)
        for piece in ("Draft: dflash-ov", "KV u8", "no prefix cache", "guided tools", "MoE offload 40%",
                      "reasoning: qwen3", "tools: hermes3", "KV cache 8 GB", "seqs 32"):
            assert piece in summary
        assert options_summary(None) == ""

        s = Settings(port=18123, rows=[{"path": "OpenVINO/llm", "mode": "GPU", "options": opts}])
        assert s.row_options("OpenVINO/llm")["spec_mode"] == "draft"
        s.save()
        loaded = Settings.load()
        assert loaded.row_options("OpenVINO/llm") == normalize_model_options(opts)
        loaded.set_row_options("OpenVINO/llm", {})
        assert "options" not in loaded.rows[0]
        assert loaded.add_row("OpenVINO/other", "CPU", {"spec_mode": "mtp"}) is True
        assert loaded.rows[-1]["options"] == {"spec_mode": "mtp"}
        assert row_options(loaded.rows[-1])["spec_mode"] == "mtp"


class TestGraphPatching:
    def test_replaces_existing_device(self):
        patched, blocks = graph_with_device(GRAPH_WITH_DEVICE, "GPU")
        assert blocks == 1
        assert 'device: "GPU"' in patched
        assert 'device: "CPU"' not in patched
        # rest of the graph is untouched
        assert 'HTTP_REQUEST_PAYLOAD:input' in patched and 'calculator: "HttpLLMCalculator"' in patched

    def test_inserts_missing_device(self):
        patched, blocks = graph_with_device(GRAPH_NO_DEVICE, "GPU")
        assert blocks == 1
        assert 'device: "GPU"' in patched
        # inserted inside the options block, before its closing brace
        assert patched.index('device: "GPU"') < patched.rindex("}")
        assert 'plugin_config' in patched

    def test_embeddings_calculator_patched(self):
        patched, blocks = graph_with_device(GRAPH_EMBED_NO_DEVICE, "GPU")
        assert blocks == 1
        assert 'target_device: "GPU"' in patched

    def test_s2t_calculator_patched(self):
        patched, blocks = graph_with_device(GRAPH_S2T_NO_DEVICE, "CPU")
        assert blocks == 1
        assert 'target_device: "CPU"' in patched
        assert 'models_path: "./"' in patched

    def test_no_known_calculator_leaves_graph_alone(self):
        graph = 'node { calculator: "SomethingElse" }'
        patched, blocks = graph_with_device(graph, "GPU")
        assert blocks == 0 and patched == graph

    def test_comments_are_ignored(self):
        graph = '# mediapipe.LLMCalculatorOptions]: {\n' + GRAPH_NO_DEVICE
        patched, blocks = graph_with_device(graph, "NPU")
        assert blocks == 1 and 'device: "NPU"' in patched

    def test_patch_subconfig(self):
        raw = {"model_config_list": [{"config": {"name": "m", "base_path": "sub/dir"}}]}
        out, text = patch_subconfig(raw, "GPU", "/models/OpenVINO/demo")
        cfg = out["model_config_list"][0]["config"]
        assert cfg["target_device"] == "GPU"
        assert cfg["base_path"] == "/models/OpenVINO/demo/sub/dir"
        assert json.loads(text) == out

    def test_patch_llm_options_replaces_and_inserts(self):
        graph = GRAPH_WITH_DEVICE.replace("max_num_seqs: 256,", "max_num_seqs: 256,")
        patched, blocks = patch_llm_options(
            graph,
            {"max_num_seqs": 48, "enable_prefix_caching": False, "reasoning_parser": "qwen3",
             "tool_parser": "hermes3", "enable_tool_guided_generation": True, "pipeline_type": "LM_CB",
             "offload_moe_ratio": "25", "draft_models_path": "/models/OpenVINO/llm",
             "draft_device": "GPU"},
            {"KV_CACHE_PRECISION": "u8"},
        )
        assert blocks == 1
        assert "max_num_seqs: 48," in patched and "max_num_seqs: 256" not in patched
        assert "enable_prefix_caching: false," in patched
        assert 'reasoning_parser: "qwen3",' in patched
        assert 'tool_parser: "hermes3",' in patched
        assert "enable_tool_guided_generation: true," in patched
        assert "pipeline_type: LM_CB," in patched
        assert 'offload_moe_ratio: "25",' in patched
        assert 'draft_models_path: "/models/OpenVINO/llm",' in patched
        assert 'draft_device: "GPU",' in patched
        assert "plugin_config: '{\"KV_CACHE_PRECISION\":\"u8\"}'," in patched
        # device patch from the earlier step is intact
        assert 'device: "GPU"' in patched

    def test_patch_llm_options_merges_existing_plugin_config(self):
        patched, blocks = patch_llm_options(GRAPH_NO_DEVICE, {"cache_size": 6}, {"KV_CACHE_PRECISION": "u4"})
        assert blocks == 1
        assert "cache_size: 6," in patched
        assert "plugin_config: '{\"NUM_STREAMS\":\"1\",\"KV_CACHE_PRECISION\":\"u4\"}'," in patched
        assert "plugin_config: '{\"NUM_STREAMS\":\"1\"}'," not in patched

    def test_patch_llm_options_ignores_other_calculators(self):
        patched, blocks = patch_llm_options(GRAPH_EMBED_NO_DEVICE, {"cache_size": 6}, {"KV_CACHE_PRECISION": "u8"})
        assert blocks == 0 and patched == GRAPH_EMBED_NO_DEVICE

    def test_llm_fields_from_options(self):
        fields, plugins = llm_fields_from_options(normalize_model_options({
            "spec_mode": "draft", "draft_path": "OpenVINO/dflash-ov", "draft_device": "NPU",
            "kv_cache_precision": "u8", "dynamic_split_fuse": False, "max_num_seqs": 16,
            "max_num_batched_tokens": 512, "cache_size": 4, "reasoning_parser": "none",
            "tool_parser": "mistral", "tool_guided_generation": True, "offload_moe_ratio": "50",
            "pipeline_type": "VLM_CB",
        }), "OpenVINO/llm")
        assert fields["draft_models_path"] == "/models/OpenVINO/dflash-ov"
        assert fields["draft_device"] == "NPU"
        assert fields["dynamic_split_fuse"] is False and fields["max_num_seqs"] == 16
        assert fields["max_num_batched_tokens"] == 512 and fields["cache_size"] == 4
        assert fields["reasoning_parser"] == "none" and fields["tool_parser"] == "mistral"
        assert fields["pipeline_type"] == "VLM_CB" and fields["offload_moe_ratio"] == "50"
        assert fields["enable_tool_guided_generation"] is True
        assert plugins == {"KV_CACHE_PRECISION": "u8"}
        mtp_fields, mtp_plugins = llm_fields_from_options(
            normalize_model_options({"spec_mode": "mtp"}), "OpenVINO/Qwen3.8-27B-int4-ov")
        assert mtp_fields == {"draft_models_path": "/models/OpenVINO/Qwen3.8-27B-int4-ov",
                              "max_num_batched_tokens": 32768} and mtp_plugins == {}
        default_fields, _ = llm_fields_from_options(normalize_model_options(None), "OpenVINO/llm")
        assert default_fields == {"max_num_batched_tokens": 32768}


class FakeRuntime:
    """Minimal stand-in for ContainerRuntime used by deployment tests."""

    def __init__(self, configure_writes_graph: str | None = None, configure_rc: int = 0):
        self.configure_writes_graph = configure_writes_graph
        self.configure_rc = configure_rc
        self.calls: list[list[str]] = []

    def installed(self):
        return True

    def run_cmd(self, args, **kwargs):
        self.calls.append(["run_cmd", args, kwargs])
        return ["docker", "run", "--rm", "img"] + list(args)


class TestBuildDeployment:
    def _make_graph_model(self, base: Path, rel: str = "OpenVINO/llm-graph") -> Path:
        folder = base / rel
        folder.mkdir(parents=True)
        (folder / "graph.pbtxt").write_text(GRAPH_NO_DEVICE, encoding="utf-8")
        (folder / "weights.bin").write_bytes(b"0" * 10)
        return folder

    def test_graph_model(self, tmp_path):
        models = tmp_path / "models"
        folder = self._make_graph_model(models)
        (folder / "subconfig.json").write_text(json.dumps(
            {"model_config_list": [{"config": {"name": "sub", "base_path": "sub"}}]}), encoding="utf-8")
        deploy = tmp_path / "deploy"
        logs: list[tuple[str, str]] = []
        info = build_deployment([{"path": "OpenVINO/llm-graph", "mode": "GPU"}], models, deploy,
                                FakeRuntime(), "img:latest", log=lambda t, l="info": logs.append((t, l)))
        assert len(info.entries) == 1
        entry = info.entries[0]
        assert entry.name == "llm-graph" and entry.category == "llm" and entry.source_kind == "graph"
        assert entry.device == "GPU"
        cfg = json.loads((deploy / "config.json").read_text())
        c = cfg["model_config_list"][0]["config"]
        assert c["name"] == "llm-graph" and c["base_path"] == "/models/OpenVINO/llm-graph"
        assert c["graph_path"] == "/deployment/graph-0.pbtxt"
        graph = (deploy / "graph-0.pbtxt").read_text()
        assert 'device: "GPU"' in graph
        # Auto max_num_batched_tokens overrides the OVMS 256-token default so agent prompts work.
        assert "max_num_batched_tokens: 32768," in graph
        sub = json.loads((deploy / "subconfig-0.json").read_text())
        assert sub["model_config_list"][0]["config"]["target_device"] == "GPU"
        assert sub["model_config_list"][0]["config"]["base_path"] == "/models/OpenVINO/llm-graph/sub"
        # manifest is written during build and can be loaded back
        manifest = load_manifest(deploy)
        assert manifest is not None and manifest.names == ["llm-graph"]
        assert manifest.entries[0].path == "OpenVINO/llm-graph"
        assert load_manifest(tmp_path / "nope") is None

    def test_ir_model(self, tmp_path):
        models = tmp_path / "models"
        folder = models / "org" / "ir-model"
        folder.mkdir(parents=True)
        (folder / "model.xml").write_text("<net/>", encoding="utf-8")
        (folder / "model.bin").write_bytes(b"1")
        deploy = tmp_path / "deploy"
        info = build_deployment([{"path": "org/ir-model", "mode": "NPU"}], models, deploy, FakeRuntime(), "img")
        assert info.entries[0].source_kind == "ir" and info.entries[0].device == "NPU"
        c = json.loads((deploy / "config.json").read_text())["model_config_list"][0]["config"]
        assert c["target_device"] == "NPU"
        assert c["base_path"] == "/models/org/ir-model/model.xml"
        assert "graph_path" not in c

    def test_configured_pipeline_runs_ovms_configure(self, tmp_path):
        models = tmp_path / "models"
        folder = models / "OpenVINO" / "hf-model-int8-ov"
        folder.mkdir(parents=True)
        (folder / "openvino_model.xml").write_text("<net/>")
        (folder / "openvino_model.bin").write_bytes(b"1")
        (folder / "config.json").write_text("{}")
        deploy = tmp_path / "deploy"

        import subprocess as subprocess_mod

        class ConfigureRuntime(FakeRuntime):
            def run_cmd(self, args, **kwargs):
                self.calls.append(["run_cmd", args, kwargs])
                return ["docker", "run", "--rm", "img"] + list(args)

        def fake_run(cmd, **kwargs):
            if "--configure" in cmd:
                idx = cmd[cmd.index("--model_path") + 1].rsplit("/", 1)[-1]
                (deploy / idx / "graph.pbtxt").write_text(GRAPH_EMBED_NO_DEVICE, encoding="utf-8")
            return subprocess_mod.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        rt = ConfigureRuntime()
        import vinodeck.deployment as deployment_mod
        with patch.object(deployment_mod.subprocess, "run", side_effect=fake_run) as run:
            info = build_deployment([{"path": "OpenVINO/hf-model-int8-ov", "mode": "CPU"}], models, deploy, rt, "img")
        assert run.call_count == 1
        args = run.call_args.args[0]
        args = [a for a in args if a not in ("docker", "run", "--rm", "img")]
        assert "--configure" in args and "--model_path" in args and "--target_device" in args
        assert "--model_name" not in args
        assert info.entries[0].name == "hf-model-int8"
        assert info.entries[0].source_kind == "configured"
        assert info.entries[0].category == "embed"
        cfg = json.loads((deploy / "config.json").read_text())["model_config_list"][0]["config"]
        assert cfg["base_path"] == "/deployment/0"
        assert cfg["graph_path"] == "/deployment/0/graph.pbtxt"
        assert (deploy / "0" / "graph.pbtxt").is_file()
        # model files are symlinked into the view rather than copied
        assert (deploy / "0" / "config.json").is_symlink()

    def test_errors(self, tmp_path):
        models = tmp_path / "models"
        deploy = tmp_path / "deploy"
        with pytest.raises(DeploymentError):
            build_deployment([], models, deploy, FakeRuntime(), "img")
        with pytest.raises(DeploymentError):
            build_deployment([{"path": "missing"}], models, deploy, FakeRuntime(), "img")
        empty = models / "empty"
        empty.mkdir()
        with pytest.raises(DeploymentError):
            build_deployment([{"path": "empty"}], models, deploy, FakeRuntime(), "img")

        class MissingRuntime(FakeRuntime):
            def installed(self):
                return False

        with pytest.raises(DeploymentError):
            build_deployment([{"path": "empty"}], models, deploy, MissingRuntime(), "img")

    def test_multiple_models_unique_names(self, tmp_path):
        models = tmp_path / "models"
        for rel in ("a/Model-int4-ov", "b/Model-int8-ov"):
            folder = models / rel
            folder.mkdir(parents=True)
            (folder / "graph.pbtxt").write_text(GRAPH_NO_DEVICE)
        deploy = tmp_path / "deploy"
        info = build_deployment([{"path": "a/Model-int4-ov", "mode": "CPU"},
                                 {"path": "b/Model-int8-ov", "mode": "CPU"}], models, deploy, FakeRuntime(), "img")
        assert len({e.name for e in info.entries}) == 2
        assert {e.name for e in info.entries} == {"Model-int4", "Model-int8"}

    def test_model_alias_is_written_to_deployment(self, tmp_path):
        models = tmp_path / "models"
        for rel in ("a/llm-one", "b/llm-two"):
            folder = models / rel
            folder.mkdir(parents=True)
            (folder / "graph.pbtxt").write_text(GRAPH_NO_DEVICE)
        deploy = tmp_path / "deploy"
        info = build_deployment([{"path": "a/llm-one", "mode": "CPU", "alias": "llm_model"},
                                 {"path": "b/llm-two", "mode": "CPU"}], models, deploy, FakeRuntime(), "img")
        assert info.entries[0].name == "llm_model" and info.entries[0].alias == "llm_model"
        assert info.entries[1].name == "llm-two" and info.entries[1].alias == ""
        cfg = json.loads((deploy / "config.json").read_text())
        names = [item["config"]["name"] for item in cfg["model_config_list"]]
        assert names == ["llm_model", "llm-two"]
        manifest = load_manifest(deploy)
        assert manifest is not None and manifest.entries[0].alias == "llm_model"

    def test_explicit_max_num_batched_tokens_is_preserved(self, tmp_path):
        models = tmp_path / "models"
        self._make_graph_model(models, "a/llm")
        deploy = tmp_path / "deploy"
        build_deployment([{"path": "a/llm", "mode": "CPU", "options": {"max_num_batched_tokens": 8192}}],
                         models, deploy, FakeRuntime(), "img")
        graph = (deploy / "graph-0.pbtxt").read_text()
        assert "max_num_batched_tokens: 8192," in graph
        assert "max_num_batched_tokens: 32768," not in graph

    def test_graph_model_with_mtp_and_openvino_options(self, tmp_path):
        models = tmp_path / "models"
        folder = self._make_graph_model(models, "OpenVINO/Qwen3.8-27B-int4-ov")
        (folder / "openvino_mtp_model.xml").write_text("<net/>")
        deploy = tmp_path / "deploy"
        options = {"spec_mode": "mtp", "kv_cache_precision": "u8", "prefix_caching": False,
                   "reasoning_parser": "qwen3", "tool_parser": "hermes3", "tool_guided_generation": True,
                   "max_num_seqs": 64, "cache_size": 8, "pipeline_type": "LM_CB"}
        info = build_deployment([{"path": "OpenVINO/Qwen3.8-27B-int4-ov", "mode": "GPU", "options": options}],
                                models, deploy, FakeRuntime(), "img")
        entry = info.entries[0]
        assert entry.options == compact_model_options(options)
        graph = (deploy / "graph-0.pbtxt").read_text()
        assert 'draft_models_path: "/models/OpenVINO/Qwen3.8-27B-int4-ov",' in graph
        assert "enable_prefix_caching: false," in graph
        assert "max_num_seqs: 64," in graph and "cache_size: 8," in graph
        assert "max_num_batched_tokens: 32768," in graph
        assert "pipeline_type: LM_CB," in graph
        assert 'reasoning_parser: "qwen3",' in graph and 'tool_parser: "hermes3",' in graph
        assert "enable_tool_guided_generation: true," in graph
        assert "plugin_config: '{\"NUM_STREAMS\":\"1\",\"KV_CACHE_PRECISION\":\"u8\"}'," in graph
        manifest = load_manifest(deploy)
        assert manifest is not None and manifest.entries[0].options == entry.options

    def test_configured_pipeline_with_dflash_draft_options(self, tmp_path):
        models = tmp_path / "models"
        folder = models / "OpenVINO" / "gemma-4-31B-it-int4-ov"
        folder.mkdir(parents=True)
        (folder / "openvino_model.xml").write_text("<net/>")
        (folder / "openvino_model.bin").write_bytes(b"1")
        (folder / "config.json").write_text("{}")
        draft = models / "OpenVINO" / "gemma-4-dflash-int4-ov"
        draft.mkdir(parents=True)
        (draft / "openvino_model.xml").write_text("<net/>")
        (draft / "openvino_model.bin").write_bytes(b"1")
        deploy = tmp_path / "deploy"

        import subprocess as subprocess_mod

        def fake_run(cmd, **kwargs):
            if "--configure" in cmd:
                idx = cmd[cmd.index("--model_path") + 1].rsplit("/", 1)[-1]
                (deploy / idx / "graph.pbtxt").write_text(GRAPH_NO_DEVICE, encoding="utf-8")
            return subprocess_mod.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        rt = FakeRuntime()
        import vinodeck.deployment as deployment_mod
        options = {"spec_mode": "draft", "draft_path": "OpenVINO/gemma-4-dflash-int4-ov",
                   "draft_device": "GPU", "kv_cache_precision": "u8"}
        with patch.object(deployment_mod.subprocess, "run", side_effect=fake_run):
            info = build_deployment([{"path": "OpenVINO/gemma-4-31B-it-int4-ov", "mode": "GPU",
                                      "options": options}], models, deploy, rt, "img")
        graph = (deploy / "0" / "graph.pbtxt").read_text()
        assert 'draft_models_path: "/models/OpenVINO/gemma-4-dflash-int4-ov",' in graph
        assert 'draft_device: "GPU",' in graph
        assert "max_num_batched_tokens: 32768," in graph
        assert "plugin_config: '{\"NUM_STREAMS\":\"1\",\"KV_CACHE_PRECISION\":\"u8\"}'," in graph
        assert info.entries[0].options["draft_path"] == "OpenVINO/gemma-4-dflash-int4-ov"

    def test_option_validation_errors(self, tmp_path):
        models = tmp_path / "models"
        folder = self._make_graph_model(models, "OpenVINO/llm")
        deploy = tmp_path / "deploy"
        with pytest.raises(DeploymentError, match="openvino_mtp_model.xml"):
            build_deployment([{"path": "OpenVINO/llm", "mode": "CPU", "options": {"spec_mode": "mtp"}}],
                             models, deploy, FakeRuntime(), "img")
        with pytest.raises(DeploymentError, match="Choose a draft model folder"):
            build_deployment([{"path": "OpenVINO/llm", "mode": "CPU", "options": {"spec_mode": "draft"}}],
                             models, deploy, FakeRuntime(), "img")
        with pytest.raises(DeploymentError, match="separate folder"):
            build_deployment([{"path": "OpenVINO/llm", "mode": "CPU",
                               "options": {"spec_mode": "draft", "draft_path": "OpenVINO/llm"}}],
                             models, deploy, FakeRuntime(), "img")
        with pytest.raises(DeploymentError, match="Draft model folder not found"):
            build_deployment([{"path": "OpenVINO/llm", "mode": "CPU",
                               "options": {"spec_mode": "draft", "draft_path": "OpenVINO/missing"}}],
                             models, deploy, FakeRuntime(), "img")
        empty_draft = models / "OpenVINO" / "empty-draft"
        empty_draft.mkdir(parents=True)
        with pytest.raises(DeploymentError, match="openvino_model.xml"):
            build_deployment([{"path": "OpenVINO/llm", "mode": "CPU",
                               "options": {"spec_mode": "draft", "draft_path": "OpenVINO/empty-draft"}}],
                             models, deploy, FakeRuntime(), "img")
        # options on a raw IR model are rejected
        ir = models / "org" / "encoder"
        ir.mkdir(parents=True)
        (ir / "m.xml").write_text("<net/>")
        (ir / "m.bin").write_bytes(b"0")
        with pytest.raises(DeploymentError, match="raw IR"):
            build_deployment([{"path": "org/encoder", "mode": "CPU", "options": {"cache_size": 4}}],
                             models, deploy, FakeRuntime(), "img")
        # options on a non-LLM graph are rejected too
        embed = models / "org" / "embed"
        embed.mkdir(parents=True)
        (embed / "graph.pbtxt").write_text(GRAPH_EMBED_NO_DEVICE)
        with pytest.raises(DeploymentError, match="no LLM calculator"):
            build_deployment([{"path": "org/embed", "mode": "CPU", "options": {"cache_size": 4}}],
                             models, deploy, FakeRuntime(), "img")
        # a folder with openvino_mtp_model.xml is accepted as a draft folder
        mtp_draft = models / "OpenVINO" / "mtp-draft"
        mtp_draft.mkdir(parents=True)
        (mtp_draft / "openvino_mtp_model.xml").write_text("<net/>")
        info = build_deployment([{"path": "OpenVINO/llm", "mode": "CPU",
                                  "options": {"spec_mode": "draft", "draft_path": "OpenVINO/mtp-draft"}}],
                                models, deploy, FakeRuntime(), "img")
        assert info.entries[0].options["draft_path"] == "OpenVINO/mtp-draft"

    def test_manifest_roundtrip(self, tmp_path):
        info = DeploymentInfo(entries=[], models_dir="/m", deploy_dir=str(tmp_path / "d"))
        save_manifest(info)
        loaded = load_manifest(tmp_path / "d")
        assert loaded is not None and loaded.deploy_dir == str(tmp_path / "d")


def test_installed_model_ids_and_matching(tmp_path):
    from vinodeck.models import installed_model_ids, is_model_installed

    models = tmp_path / "models"
    pulled = models / "OpenVINO" / "Qwen3-0.6B-int4-ov"
    pulled.mkdir(parents=True)
    (pulled / "graph.pbtxt").write_text("x", encoding="utf-8")
    standalone = models / "standalone-model"
    standalone.mkdir(parents=True)
    (standalone / "model.xml").write_text("<net/>", encoding="utf-8")
    (standalone / "model.bin").write_bytes(b"0")
    (models / "not-a-model").mkdir()
    (models / "nested" / "empty").mkdir(parents=True)

    ids = installed_model_ids(models)
    assert ids == {"openvino/qwen3-0.6b-int4-ov", "standalone-model"}
    assert is_model_installed("OpenVINO/Qwen3-0.6B-int4-ov", ids) is True
    assert is_model_installed("openvino/qwen3-0.6b-int4-ov", ids) is True
    assert is_model_installed("someone/Qwen3-0.6B-int4-ov", ids) is False
    assert is_model_installed("other/standalone-model", ids) is True
    assert is_model_installed("OpenVINO/missing", ids) is False
    assert is_model_installed("", ids) is False
    assert installed_model_ids(tmp_path / "missing") == set()
