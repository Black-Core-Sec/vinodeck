"""Host hardware detection: CPU, RAM and Intel GPU / NPU availability for accelerators."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field

from .i18n import tr

INTEL_VENDOR = "0x8086"
DEVICE_NODES = {"GPU": ["/dev/dri"], "NPU": ["/dev/accel", "/dev/dri"], "MULTI": ["/dev/dri"], "CPU": []}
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
class HardwareInfo:
    cpu_name: str = "CPU"
    cores: int = 0
    ram_total: int = 0
    ram_available: int = 0
    gpu: AcceleratorStatus = field(default_factory=lambda: AcceleratorStatus("GPU", False, "missing"))
    npu: AcceleratorStatus = field(default_factory=lambda: AcceleratorStatus("NPU", False, "missing"))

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


def detect_hardware(pci: list[tuple[str, str]] | None = None,
                    device_nodes: dict[str, str] | None = None) -> HardwareInfo:
    nodes = device_nodes or {"GPU": "/dev/dri", "NPU": "/dev/accel"}
    pci_devices = read_pci_devices() if pci is None else pci
    total, available = _ram_info()
    gpu = evaluate_accelerator("GPU", pci_devices, _has_node(nodes["GPU"]), nodes)
    npu = evaluate_accelerator("NPU", pci_devices, _has_node(nodes["NPU"]), nodes)
    return HardwareInfo(
        cpu_name=_cpu_name(), cores=os.cpu_count() or 0, ram_total=total, ram_available=available,
        gpu=gpu, npu=npu,
    )


def fit_assessment(size_bytes: int | None, ram_total: int) -> tuple[str, str]:
    """Return (level, text): level is fits | tight | too_big | unknown."""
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
