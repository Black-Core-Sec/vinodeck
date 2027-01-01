"""Thin wrapper around the Docker (or Podman) CLI.

Everything that talks to the container runtime goes through this module, which
keeps the rest of the app easy to test with a fake runtime.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass

from .config import PULL_CONTAINER_PREFIX
from .i18n import tr


@dataclass
class RuntimeStatus:
    installed: bool
    binary: str | None
    kind: str
    version: str = ""
    daemon_ok: bool = False
    error: str = ""

    @property
    def ready(self) -> bool:
        return self.installed and self.daemon_ok


def friendly_docker_error(text: str) -> str:
    """Turn common Docker CLI failures into one actionable sentence."""
    lower = (text or "").lower()
    if "permission denied" in lower and ("docker.sock" in lower or "connect" in lower):
        return tr("No access to the Docker daemon. Add your user to the docker group and log in again.")
    if "cannot connect to the docker daemon" in lower or "is the docker daemon running" in lower \
            or "failed to connect to the docker api" in lower or "connection refused" in lower:
        return tr("Docker daemon is not running. Start it with: sudo systemctl enable --now docker")
    if "port is already allocated" in lower or "address already in use" in lower or "bind for" in lower and "failed" in lower:
        return tr("The port is already in use by another process. Pick another port in Settings.")
    if "no such image" in lower or "pull access denied" in lower or "manifest unknown" in lower:
        return tr("The container image could not be found. Check the image name in Settings or your network connection.")
    if "no such container" in lower:
        return tr("Container not found.")
    return tr("Docker command failed.")


class ContainerRuntime:
    """Docker (preferred) or Podman command builder."""

    def __init__(self, binary: str | None = None):
        forced = os.environ.get("VINODECK_RUNTIME", "").strip()
        if binary:
            chosen = binary
        elif forced:
            chosen = shutil.which(forced) or forced
        else:
            chosen = shutil.which("docker") or shutil.which("podman") or ""
        self.binary = chosen or ""
        self.kind = os.path.basename(self.binary).lower() if self.binary else (forced.lower() or "docker")

    @property
    def display_name(self) -> str:
        return "Podman" if self.kind == "podman" else "Docker"

    def base_cmd(self) -> list[str]:
        return [self.binary or "docker"]

    def installed(self) -> bool:
        return bool(self.binary) and (os.path.isabs(self.binary) and os.access(self.binary, os.X_OK) or bool(shutil.which(self.binary)))

    def _run(self, args: list[str], timeout: float = 15) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(self.base_cmd() + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, timeout=timeout, env=self._env())
        except FileNotFoundError:
            return subprocess.CompletedProcess(self.base_cmd() + args, 127, "", "runtime binary not found")
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(self.base_cmd() + args, 124, "", "command timed out")

    @staticmethod
    def _env() -> dict:
        env = dict(os.environ)
        env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        env.setdefault("DO_NOT_TRACK", "1")
        return env

    # --- status ---------------------------------------------------------------
    def status(self) -> RuntimeStatus:
        if not self.installed():
            hint = tr("Docker was not found. Install Docker, e.g.: sudo pacman -S docker docker-buildx")
            if self.kind == "podman":
                hint = tr("Podman was not found. Install it, e.g.: sudo pacman -S podman")
            return RuntimeStatus(False, None, self.kind, error=hint)
        version_proc = self._run(["version", "--format", "{{.Server.Version}}"], timeout=8)
        version = version_proc.stdout.strip() if version_proc.returncode == 0 else ""
        info = self._run(["info", "--format", "{{.ServerVersion}}"], timeout=8)
        if info.returncode == 0:
            server = info.stdout.strip() or version
            return RuntimeStatus(True, self.binary, self.kind, version=server, daemon_ok=True)
        raw = (info.stderr or info.stdout or "").strip()
        return RuntimeStatus(True, self.binary, self.kind, version=version, daemon_ok=False,
                             error=friendly_docker_error(raw))

    def version(self) -> str:
        proc = self._run(["version", "--format", "{{.Server.Version}}"], timeout=8)
        if proc.returncode != 0:
            proc = self._run(["version", "--format", "{{.Client.Version}}"], timeout=8)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    # --- user / devices -------------------------------------------------------
    def user_args(self) -> list[str]:
        """Run OVMS containers as the invoking user on Docker so files in ~/models belong to them."""
        if self.kind == "podman":
            return ["--user", "0:0"]
        return ["--user", f"{os.getuid()}:{os.getgid()}"]

    @staticmethod
    def group_args(gids: list[int]) -> list[str]:
        result: list[str] = []
        for gid in gids:
            result += ["--group-add", str(gid)]
        return result

    # --- containers -----------------------------------------------------------
    def container_info(self, name: str) -> dict | None:
        proc = self._run(["inspect", name], timeout=8)
        if proc.returncode != 0:
            return None
        try:
            data = json.loads(proc.stdout)
            if isinstance(data, list) and data:
                return data[0]
        except ValueError:
            pass
        return None

    def is_running(self, name: str) -> bool:
        info = self.container_info(name)
        return bool(info and info.get("State", {}).get("Running"))

    def remove_container(self, name: str, force: bool = True) -> tuple[bool, str]:
        if not self.installed():
            return True, ""
        if self.container_info(name) is None:
            return True, ""
        proc = self._run(["rm", *(["-f"] if force else []), name], timeout=30)
        if proc.returncode == 0:
            return True, ""
        return False, (proc.stderr or proc.stdout).strip()

    def logs(self, name: str, tail: int = 200) -> str:
        proc = self._run(["logs", "--tail", str(tail), name], timeout=15)
        return (proc.stdout or "") + (proc.stderr or "")

    def image_exists(self, image: str) -> bool:
        return self._run(["image", "inspect", image], timeout=10).returncode == 0

    # --- commands -------------------------------------------------------------
    def run_cmd(self, args: list[str], *, name: str | None = None, detach: bool = False,
                volumes: list[tuple[str, str, str]] | None = None, devices: list[str] | None = None,
                ports: list[tuple[str, int, int]] | None = None, user: bool = False,
                group_gids: list[int] | None = None, env_names: list[str] | None = None,
                labels: dict[str, str] | None = None, image: str = "",
                network: str | None = None) -> list[str]:
        cmd = self.base_cmd() + ["run"]
        if detach:
            cmd += ["-d"]
        else:
            cmd += ["--rm"]
        if name:
            cmd += ["--name", name]
        if network:
            cmd += ["--network", network]
        for key, value in (labels or {}).items():
            cmd += ["--label", f"{key}={value}"]
        for host, container, mode in volumes or []:
            cmd += ["-v", f"{host}:{container}:{mode}" if mode else f"{host}:{container}"]
        for device in devices or []:
            cmd += ["--device", device]
        for host_ip, host_port, container_port in ports or []:
            published = f"{host_ip}:{host_port}:{container_port}" if host_ip else f"{host_port}:{container_port}"
            cmd += ["-p", published]
        if user:
            cmd += self.user_args()
            if self.kind != "podman":
                cmd += self.group_args(group_gids or [])
        for env_name in env_names or []:
            cmd += ["-e", env_name]
        cmd.append(image)
        cmd += list(args)
        return cmd

    def pull_model_name(self, repo_id: str) -> str:
        digest = hashlib.sha1(repo_id.encode("utf-8")).hexdigest()[:6]
        slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in repo_id.rsplit("/", 1)[-1].lower())[:28].strip("-")
        return f"{PULL_CONTAINER_PREFIX}-{slug or 'model'}-{digest}"

    def pull_model_cmd(self, repo_id: str, task: str | None, models_dir: str, image: str,
                       name: str | None = None) -> list[str]:
        args = ["--pull", "--source_model", repo_id, "--model_repository_path", "/models"]
        if task:
            args += ["--task", task]
        return self.run_cmd(
            args, name=name or self.pull_model_name(repo_id),
            volumes=[(os.path.abspath(models_dir), "/models", "z")],
            env_names=["HF_TOKEN"] if os.environ.get("HF_TOKEN") else [],
            labels={"vinodeck.managed": "true", "vinodeck.role": "pull"},
            user=True, image=image,
        )

    def server_cmd(self, *, name: str, image: str, models_dir: str, deployment_dir: str, port: int,
                   localhost_only: bool, verbose: bool, devices: list[str], group_gids: list[int]) -> list[str]:
        host_ip = "127.0.0.1" if localhost_only else ""
        args = ["--rest_port", str(port), "--config_path", "/deployment/config.json"]
        if verbose:
            args += ["--log_level", "DEBUG"]
        return self.run_cmd(
            args, name=name, detach=True,
            volumes=[(os.path.abspath(models_dir), "/models", "z"),
                     (os.path.abspath(deployment_dir), "/deployment", "z")],
            ports=[(host_ip, port, port)], devices=devices, user=True, group_gids=group_gids,
            labels={"vinodeck.managed": "true", "vinodeck.role": "server"},
            env_names=[n for n in ("HF_TOKEN",) if os.environ.get(n)], image=image,
        )

    def converter_cmd(self, *, name: str, image: str, job_dir: str, staging_dir: str, cache_dir: str,
                      source_volume: tuple[str, str, str] | None = None) -> list[str]:
        """One-shot conversion container. Local sources run without network access."""
        volumes = [(os.path.abspath(job_dir), "/job", "z"),
                   (os.path.abspath(staging_dir), "/output", "z"),
                   (os.path.abspath(cache_dir), "/cache", "z")]
        if source_volume:
            host, container, mode = source_volume
            volumes.append((os.path.abspath(host), container, mode or "ro,z"))
        return self.run_cmd(
            [], name=name, detach=False, volumes=volumes,
            env_names=["HF_TOKEN"] if not source_volume and os.environ.get("HF_TOKEN") else [],
            labels={"vinodeck.managed": "true", "vinodeck.role": "convert"},
            user=True, image=image, network="none" if source_volume else None,
        )


def pull_progress_from_line(line: str) -> tuple[int | None, str | None]:
    """Parse `ovms --pull` output. Returns (percent or None, current file description or None)."""
    import re

    match = re.search(r"Progress:\s*\[[^\]]*\]\s*(\d+(?:\.\d+)?)%\s+of\s+([0-9.]+\s*[KMG]?B)", line)
    if match:
        return int(float(match.group(1))), None
    match = re.search(r"Downloading lfs size:\s*([0-9.]+\s*[KMG]?B)\s+file:\s*(\S+)", line)
    if match:
        filename = os.path.basename(match.group(2))
        return None, f"{filename} · {match.group(1)}"
    match = re.search(r"Graph:\s*graph\.pbtxt created", line)
    if match:
        return 100, None
    return None, None


def is_noise_line(line: str) -> bool:
    """Git/LFS progress chatter that should not fill the console."""
    stripped = line.strip()
    if not stripped:
        return True
    noisy_prefixes = (
        "remote: Enumerating", "remote: Counting", "remote: Compressing", "Receiving objects:",
        "Resolving deltas:", "Checking out files:", "Downloading lfs", "Progress:", "Filtering content:",
    )
    return stripped.startswith(noisy_prefixes) or stripped.endswith("done.") and stripped.startswith("remote:")
