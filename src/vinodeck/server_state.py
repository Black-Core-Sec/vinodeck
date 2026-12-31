"""Inspect the managed OVMS container and expose a single ServerStatus for the UI."""
from __future__ import annotations

from dataclasses import dataclass, field

from .api_client import check_health, probe_models
from .config import CONTAINER_NAME, Settings, deployment_dir
from .deployment import DeploymentInfo, load_manifest
from .i18n import tr
from .util import shorten

STATE_LABELS = {
    "stopped": "Stopped",
    "starting": "Starting…",
    "running": "Running",
    "error": "Container error",
    "external": "External OVMS",
    "docker_missing": "Docker not found",
    "docker_unavailable": "Docker unavailable",
}
STATE_TONES = {
    "stopped": "muted", "starting": "amber", "running": "green", "error": "red",
    "external": "blue", "docker_missing": "red", "docker_unavailable": "red",
}


@dataclass
class ServerStatus:
    state: str = "stopped"
    port: int = 8000
    container_running: bool = False
    api_up: bool = False
    served_models: list[str] = field(default_factory=list)
    deployment: DeploymentInfo | None = None
    error: str = ""
    detail: str = ""
    runtime_version: str = ""
    runtime_kind: str = ""

    @property
    def active(self) -> bool:
        """True when an API answers (managed or external)."""
        return self.api_up and self.state in ("running", "starting", "external")

    @property
    def managed(self) -> bool:
        return self.state in ("running", "starting", "error")

    @property
    def tone(self) -> str:
        return STATE_TONES.get(self.state, "muted")

    @property
    def label(self) -> str:
        return tr(STATE_LABELS.get(self.state, self.state))

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def inspect_server(runtime, settings: Settings, timeout: float = 0.7) -> ServerStatus:
    """One-shot synchronous status read; cheap enough to call from a timer."""
    port = settings.port
    status = ServerStatus(port=port)
    try:
        rt_status = runtime.status()
    except Exception as exc:  # a broken runtime wrapper should never crash the UI
        status.state, status.error = "docker_unavailable", str(exc)
        return status
    status.runtime_kind = rt_status.kind
    if not rt_status.installed:
        status.state, status.error = "docker_missing", rt_status.error
        return status
    if not rt_status.daemon_ok:
        status.state, status.error = "docker_unavailable", rt_status.error
        return status
    status.runtime_version = rt_status.version

    deployment = load_manifest(deployment_dir())
    status.deployment = deployment
    info = runtime.container_info(CONTAINER_NAME)
    base_url = status.base_url
    if info:
        state = (info.get("State") or {})
        running = bool(state.get("Running"))
        status.container_running = running
        if running:
            rest_up, health_models = check_health(base_url, timeout=timeout)
            status.api_up = rest_up
            api_ids = [str(m.get("id")) for m in health_models if m.get("id")]
            if deployment and deployment.entries:
                if rest_up:
                    _up, ready, _ids = probe_models(base_url, deployment.names, timeout=timeout)
                    status.served_models = [n for n in deployment.names if n in ready] or api_ids
                else:
                    status.served_models = []
            else:
                status.served_models = api_ids
            if rest_up and (not deployment or not deployment.entries or status.served_models):
                status.state = "running"
                status.detail = tr("Managed container “{name}” is serving {n} model(s).").format(
                    name=CONTAINER_NAME, n=max(1, len(status.served_models)))
            else:
                status.state = "starting"
                status.detail = tr("The container is running; models are still loading.")
        else:
            exit_code = state.get("ExitCode", 0)
            status.state = "error"
            status.detail = tr("Container “{name}” is not running (status: {state}, exit code {code}).").format(
                name=CONTAINER_NAME, state=state.get("Status", "unknown"), code=exit_code)
            logs = runtime.logs(CONTAINER_NAME, tail=40)
            error_lines = [line.strip() for line in logs.splitlines()
                           if any(word in line.lower() for word in ("error", "failed", "exception", "cannot", "no such"))]
            status.error = shorten(error_lines[-1] if error_lines else logs.strip().splitlines()[-1] if logs.strip() else "", 240)
        return status

    # No container managed by us: maybe another OVMS instance is already serving on this port.
    try:
        rest_up, health_models = check_health(base_url, timeout=timeout)
    except Exception:
        rest_up, health_models = False, []
    if rest_up:
        status.api_up = True
        status.state = "external"
        status.served_models = [str(m.get("id")) for m in health_models if m.get("id")]
        status.detail = tr("Another OVMS instance is answering on port {port}.").format(port=port)
    else:
        status.state = "stopped"
        status.detail = tr("No OVMS container is running.")
    return status
