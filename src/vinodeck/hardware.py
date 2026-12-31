"""Host hardware detection: CPU, RAM, GPU VRAM and Intel GPU / NPU availability for accelerators."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Iterable

from .i18n import tr
from .util import human_size

INTEL_VENDOR = "0x8086"
DEVICE_NODES = {"GPU": ["/dev/dri"], "NPU": ["/dev/accel", "/dev/dri"], "MULTI": ["/dev/dri"], "CPU": []}
ESTIMATE_OVERHEAD = 1.25
_VRAM_TOTAL_FILES = ("lmem_total_bytes", "mem_info_vram_total", "tile0/lmem_total_bytes")
_VRAM_USED_FILES = ("lmem_used_bytes", "mem_info_vram_used", "tile0/lmem_used_bytes")
_VRAM_FREE_FILES = ("lmem_free_bytes", "mem_info_vram_free", "tile0/lmem_free_bytes")
MODE_TITLES = {"CPU": "CPU only", "GPU": "Intel GPU", "NPU": "Intel NPU", "MULTI": "Hybrid GPU + CPU"}
MODE_DESCRIPTIONS = {
    "CPU": "Works on any x86-64 machine",
    "GPU": "Fastest generation on Intel graphics",
    "NPU": "Quiet and efficient, ideal on battery",
    "MULTI": "Splits work between GPU and CPU",
}
MODE_ICONS = {"CPU": "cpu", "GPU": "gpu", "NPU": "zap", "MULTI": "layers"}


@dataclass
class AcceleratorStatus:
    kind: str  # GPU | NPU
    available: bool
    reason: str  # ok | missing | other | hidden | unknown
    device: str = ""

    def text(self) -> str:
        if self.available:
            return tr("detected")
        return {
            "other": tr("not Intel"),
            "hidden": tr("device node hidden"),
            "missing": tr("not found"),
        }.get(self.reason, tr("not found"))


@dataclass
class VramInfo:
    """GPU memory: dedicated VRAM when available, otherwise shared system RAM (iGPU)."""

    total: int = 0
    available: int = 0
    used: int = 0
    shared: bool = False
    known: bool = False
    name: str = ""
    source: str = ""

    @property
    def dedicated(self) -> bool:
        return not self.shared and self.known and self.total > 0

    def text(self) -> str:
        if self.shared:
            return tr("shared with RAM")
        if self.dedicated:
            return tr("dedicated")
        return tr("unknown")


@dataclass
class HardwareInfo:
    cpu_name: str = "CPU"
    cores: int = 0
    ram_total: int = 0
    ram_available: int = 0
    gpu: AcceleratorStatus = field(default_factory=lambda: AcceleratorStatus("GPU", False, "missing"))
    npu: AcceleratorStatus = field(default_factory=lambda: AcceleratorStatus("NPU", False, "missing"))
    vram: VramInfo = field(default_factory=VramInfo)

    def gpu_memory_kind(self) -> str:
        """'vram' (dedicated GPU memory), 'shared' (iGPU uses RAM) or 'unknown'."""
        if self.vram.shared:
            return "shared"
        if self.vram.dedicated:
            return "vram"
        return "unknown"

    def fit_for_mode(self, size_bytes: int | None, mode: str, extra_bytes: int = 0) -> tuple[str, str, str]:
        """Return (level, text, kind) for one model placed on the given accelerator mode.

        kind is 'ram', 'vram', 'shared' or 'multi'. VRAM is only checked when a dedicated GPU
        memory size was detected; an integrated GPU uses shared system RAM.
        """
        estimated = estimate_memory(size_bytes) + max(0, int(extra_bytes or 0))
        if mode == "CPU":
            level, text = fit_estimate(estimated, self.ram_total, "ram")
            return level, text, "ram"
        if mode == "NPU":
            level, text = fit_estimate(estimated, self.ram_total, "shared")
            return level, text, "shared"
        gpu_kind = self.gpu_memory_kind()
        if mode == "GPU":
            if gpu_kind == "vram":
                level, text = fit_estimate(estimated, self.vram.total, "vram")
                return level, text, "vram"
            if gpu_kind == "shared":
                level, text = fit_estimate(estimated, self.ram_total, "shared")
                return level, text, "shared"
            return "unknown", tr("VRAM unknown"), "vram"
        if mode == "MULTI":
            if gpu_kind == "vram":
                ram_level, ram_text = fit_estimate(estimated, self.ram_total, "ram")
                vram_level, vram_text = fit_estimate(estimated, self.vram.total, "vram")
                level = _worst_level([ram_level, vram_level])
                if level == "fits":
                    return level, tr("Fits in RAM and VRAM"), "multi"
                if level == "tight":
                    return level, tr("Tight fit in RAM or VRAM"), "multi"
                if level == "too_big":
                    return level, tr("Larger than available memory"), "multi"
                return "unknown", ram_text if ram_level != "unknown" else vram_text, "multi"
            if gpu_kind == "shared":
                level, text = fit_estimate(estimated, self.ram_total, "shared")
                return level, text, "shared"
            level, text = fit_estimate(estimated, self.ram_total, "ram")
            return level, text, "ram"
        level, text = fit_estimate(estimated, self.ram_total, "ram")
        return level, text, "ram"

    def fit_deployment(self, entries: Iterable[tuple[int | None, str, int]]) -> tuple[str, str]:
        """Overall memory fit for deployment entries: (size_bytes, mode, extra_bytes)."""
        ram_estimated = 0
        vram_estimated = 0
        has_rows = False
        unknown_gpu = False
        gpu_kind = self.gpu_memory_kind()
        for size_bytes, mode, extra in entries:
            has_rows = True
            estimate = estimate_memory(size_bytes) + max(0, int(extra or 0))
            if mode in ("CPU", "NPU"):
                ram_estimated += estimate
            elif mode == "GPU":
                if gpu_kind == "vram":
                    vram_estimated += estimate
                elif gpu_kind == "shared":
                    ram_estimated += estimate
                else:
                    unknown_gpu = True
            elif mode == "MULTI":
                if gpu_kind == "vram":
                    ram_estimated += estimate
                    vram_estimated += estimate
                else:
                    ram_estimated += estimate
            else:
                ram_estimated += estimate
        if not has_rows:
            return "unknown", tr("Size unknown")
        ram_fit = fit_estimate(ram_estimated, self.ram_total, "ram") if ram_estimated else None
        vram_fit = fit_estimate(vram_estimated, self.vram.total, "vram") if vram_estimated else None
        if ram_fit and vram_fit:
            level = _worst_level([ram_fit[0], vram_fit[0]])
            if unknown_gpu and level in ("fits", "unknown"):
                return "unknown", tr("Fits in RAM · VRAM unknown")
            if level == "fits":
                return level, tr("Fits in RAM and VRAM")
            if level == "tight":
                return level, tr("Tight fit in RAM or VRAM")
            if level == "too_big":
                return level, tr("Larger than available memory")
            return level, ram_fit[1]
        if ram_fit:
            if unknown_gpu:
                if ram_fit[0] in ("fits", "unknown"):
                    return "unknown", tr("Fits in RAM · VRAM unknown")
                return ram_fit
            return ram_fit
        if vram_fit:
            if unknown_gpu and vram_fit[0] in ("fits", "unknown"):
                return "unknown", tr("Fits in RAM · VRAM unknown")
            return vram_fit
        if unknown_gpu:
            return "unknown", tr("VRAM unknown")
        return "unknown", tr("Size unknown")

    def vram_summary(self) -> str:
        """Short human-readable GPU memory line for tooltips and labels."""
        if self.vram.shared:
            return tr("Shared with system RAM ({size})").format(size=human_size(self.ram_total))
        if self.vram.dedicated:
            return tr("Dedicated VRAM: {total} (available {free})").format(
                total=human_size(self.vram.total), free=human_size(self.vram.available))
        return tr("VRAM unknown")

    def mode_status(self, mode: str) -> AcceleratorStatus:
        if mode == "CPU":
            return AcceleratorStatus("CPU", True, "ok", self.cpu_name)
        if mode == "GPU":
            return self.gpu
        if mode == "MULTI":
            return AcceleratorStatus("MULTI", self.gpu.available, self.gpu.reason, self.gpu.device)
        if mode == "NPU":
            return self.npu
        return AcceleratorStatus("CPU", True, "ok", self.cpu_name)

    def mode_label(self, mode: str) -> str:
        status = self.mode_status(mode)
        title = tr(MODE_TITLES.get(mode, mode))
        return f"{title} · {status.text()}"

    def recommended_mode(self) -> str:
        if self.gpu.available:
            return "GPU"
        return "CPU"

    def devices_for(self, modes: list[str] | tuple[str, ...]) -> list[str]:
        """Existing device paths to pass to Docker for the selected accelerator modes."""
        nodes: list[str] = []
        for mode in modes:
            for node in DEVICE_NODES.get(mode, []):
                if node not in nodes and os.path.exists(node):
                    nodes.append(node)
        return nodes


def read_pci_devices(sys_root: str = "/sys/bus/pci/devices") -> list[tuple[str, str]] | None:
    """Return [(vendor_id, class_code)] from sysfs, falling back to lspci. None if unavailable."""
    devices: list[tuple[str, str]] = []
    try:
        for entry in sorted(os.listdir(sys_root)):
            base = os.path.join(sys_root, entry)
            try:
                vendor = open(os.path.join(base, "vendor"), encoding="ascii").read().strip().lower()
                klass = open(os.path.join(base, "class"), encoding="ascii").read().strip().lower()
            except OSError:
                continue
            devices.append((vendor, klass))
    except OSError:
        devices = []
    if devices:
        return devices
    lspci = shutil.which("lspci")
    if not lspci:
        return None
    try:
        proc = subprocess.run([lspci, "-n"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in proc.stdout.splitlines():
        # lspci -n: "00:02.0 0300: 8086:9a49" -> class 0300, vendor 8086
        match = re.match(r"^\S+\s+([0-9a-fA-F]{4}):\s+([0-9a-fA-F]{4}):", line.strip())
        if match:
            devices.append(("0x" + match.group(2).lower(), "0x" + match.group(1).lower()))
    return devices or None


def _has_node(path: str) -> bool:
    return os.path.isdir(path) and bool(os.listdir(path))


def evaluate_accelerator(kind: str, pci: list[tuple[str, str]] | None, has_node: bool,
                         device_nodes: dict[str, str] | None = None) -> AcceleratorStatus:
    """Pure decision logic, separated for tests."""
    prefixes = ("03",) if kind == "GPU" else ("1200",)

    def normalized(klass: str) -> str:
        value = (klass or "").lower()
        return value[2:] if value.startswith("0x") else value

    intel = None if pci is None else any(
        v.lower() == INTEL_VENDOR and normalized(c).startswith(prefixes) for v, c in pci)
    device = ""
    if pci:
        for vendor, klass in pci:
            if normalized(klass).startswith(("03", "1200")):
                device = "Intel" if vendor.lower() == INTEL_VENDOR else "PCI"
                break
    if has_node:
        if intel is False:
            return AcceleratorStatus(kind, False, "other", device)
        return AcceleratorStatus(kind, True, "ok", device or "Intel")
    if intel:
        return AcceleratorStatus(kind, False, "hidden", device or "Intel")
    return AcceleratorStatus(kind, False, "missing", device)


def _ram_info() -> tuple[int, int]:
    total = available = 0
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return total, available


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "CPU"


def _read_int(path: str) -> int:
    try:
        with open(path, encoding="ascii", errors="ignore") as handle:
            return max(0, int(handle.read().strip() or 0))
    except (OSError, ValueError):
        return 0


def read_gpu_memory(drm_root: str = "/sys/class/drm") -> VramInfo:
    """Detect GPU memory from DRM sysfs.

    Dedicated VRAM is read from the first card exposing lmem_total_bytes / mem_info_vram_total.
    A card without dedicated memory (Intel integrated GPU) is reported as shared system memory.
    """
    try:
        entries = sorted(os.listdir(drm_root))
    except OSError:
        return VramInfo()
    cards = [name for name in entries if re.fullmatch(r"card\d+", name)]
    any_card = False
    for card in cards:
        device = os.path.join(drm_root, card, "device")
        if not os.path.isdir(device):
            continue
        any_card = True

        def first_file(candidates: tuple[str, ...]) -> str:
            for relative in candidates:
                path = os.path.join(device, relative)
                if os.path.isfile(path):
                    return path
            return ""

        total_path = first_file(_VRAM_TOTAL_FILES)
        if not total_path:
            # Some drivers nest local memory per tile (tile0/lmem_total_bytes, tile1/...).
            tile_paths = sorted(glob.glob(os.path.join(device, "tile*", "lmem_total_bytes")))
            total_path = tile_paths[0] if tile_paths else ""
        total = _read_int(total_path) if total_path else 0
        if total <= 0:
            continue
        used_path = first_file(_VRAM_USED_FILES)
        free_path = first_file(_VRAM_FREE_FILES)
        used = _read_int(used_path) if used_path else 0
        free = _read_int(free_path) if free_path else 0
        if not free and used:
            free = max(0, total - used)
        if used and not free:
            free = max(0, total - used)
        if not used and free:
            used = max(0, total - free)
        if not free and not used:
            free = total
        return VramInfo(total=total, available=free, used=used, shared=False, known=True, source="sysfs")
    if any_card:
        return VramInfo(shared=True, known=True, source="sysfs")
    return VramInfo()


def _gpu_model_name() -> str:
    """Best-effort human-readable GPU name from lspci (optional, never fatal)."""
    lspci = shutil.which("lspci")
    if not lspci:
        return ""
    try:
        proc = subprocess.run([lspci, "-mm"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                              timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    for line in proc.stdout.splitlines():
        fields = re.findall(r'"([^"]*)"', line)
        if len(fields) < 4:
            continue
        klass = fields[1].lower()
        if "vga" not in klass and "display" not in klass and "3d" not in klass:
            continue
        vendor, device = fields[2].strip(), fields[3].strip()
        name = f"{vendor} {device}".strip()
        return re.sub(r"\s+", " ", name)
    return ""


def detect_hardware(pci: list[tuple[str, str]] | None = None,
                    device_nodes: dict[str, str] | None = None,
                    drm_root: str = "/sys/class/drm") -> HardwareInfo:
    nodes = device_nodes or {"GPU": "/dev/dri", "NPU": "/dev/accel"}
    pci_devices = read_pci_devices() if pci is None else pci
    total, available = _ram_info()
    gpu = evaluate_accelerator("GPU", pci_devices, _has_node(nodes["GPU"]), nodes)
    npu = evaluate_accelerator("NPU", pci_devices, _has_node(nodes["NPU"]), nodes)
    vram = read_gpu_memory(drm_root)
    if not vram.known and gpu.available:
        # Intel GPU is usable but sysfs did not expose dedicated memory: treat it as shared RAM.
        vram = VramInfo(shared=True, known=True, source="assumed")
    if not vram.name:
        vram.name = _gpu_model_name()
    return HardwareInfo(
        cpu_name=_cpu_name(), cores=os.cpu_count() or 0, ram_total=total, ram_available=available,
        gpu=gpu, npu=npu, vram=vram,
    )


def estimate_memory(size_bytes: int | None, cache_gb: int = 0) -> int:
    """Rough runtime memory estimate: weights × 1.25 plus an optional fixed KV cache size."""
    if not size_bytes or size_bytes <= 0:
        return 0
    return int(size_bytes * ESTIMATE_OVERHEAD) + max(0, int(cache_gb or 0)) * 1024**3


def _fit_texts(kind: str) -> dict[str, str]:
    if kind == "vram":
        return {"fits": tr("Fits in VRAM"), "tight": tr("Tight fit in VRAM"),
                "too_big": tr("Larger than VRAM")}
    if kind == "shared":
        return {"fits": tr("Fits in shared GPU memory"), "tight": tr("Tight fit in shared GPU memory"),
                "too_big": tr("Larger than shared GPU memory")}
    return {"fits": tr("Fits in RAM"), "tight": tr("Tight fit in RAM"), "too_big": tr("Larger than RAM")}


def fit_estimate(estimated_bytes: int | None, capacity: int, kind: str = "ram") -> tuple[str, str]:
    """Compare an estimated memory footprint with available capacity (RAM, VRAM or shared)."""
    if not estimated_bytes or estimated_bytes <= 0:
        return "unknown", tr("Size unknown")
    if kind == "vram" and not capacity:
        return "unknown", tr("VRAM unknown")
    if not capacity:
        return "unknown", tr("RAM unknown") if kind == "ram" else tr("Memory unknown")
    ratio = estimated_bytes / float(capacity)
    texts = _fit_texts(kind)
    if ratio <= 0.6875:
        return "fits", texts["fits"]
    if ratio <= 1.0625:
        return "tight", texts["tight"]
    return "too_big", texts["too_big"]


def _worst_level(levels: list[str]) -> str:
    rank = {"too_big": 3, "tight": 2, "fits": 1, "unknown": 0}
    return max(levels, key=lambda level: rank.get(level, 0)) if levels else "unknown"


def fit_assessment(size_bytes: int | None, ram_total: int) -> tuple[str, str]:
    """Return (level, text): level is fits | tight | too_big | unknown (legacy RAM-only helper)."""
    if not size_bytes or size_bytes <= 0:
        return "unknown", tr("Size unknown")
    if not ram_total:
        return "unknown", tr("RAM unknown")
    ratio = size_bytes / float(ram_total)
    if ratio <= 0.55:
        return "fits", tr("Fits in RAM")
    if ratio <= 0.85:
        return "tight", tr("Tight fit in RAM")
    return "too_big", tr("Larger than RAM")


def mode_choices(info: HardwareInfo) -> list[tuple[str, str]]:
    return [(mode, info.mode_label(mode)) for mode in ("GPU", "NPU", "MULTI", "CPU")]


def device_groups_for(nodes: list[str]) -> list[int]:
    """Supplementary GIDs owning device files under /dev/dri, /dev/accel, ... (for docker --group-add)."""
    gids: set[int] = set()
    for node in nodes:
        paths = glob.glob(os.path.join(node, "*")) if os.path.isdir(node) else [node]
        for path in paths:
            try:
                gids.add(os.stat(path).st_gid)
            except OSError:
                continue
        try:
            gids.add(os.stat(node).st_gid)
        except OSError:
            pass
    gids.discard(0)
    gids.discard(os.getgid())
    return sorted(gids)
