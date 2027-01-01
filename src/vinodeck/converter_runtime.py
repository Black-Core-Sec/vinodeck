"""Qt task integration for model conversion jobs."""
from __future__ import annotations

from .tasks import Task


class ConversionTask(Task):
    """Task that also stops its named converter container when cancelled.

    ``docker run`` may outlive the attached CLI process after it is terminated, so
    cancellation force-removes the container by name in addition to stopping the CLI.
    """

    def __init__(self, job_function, runtime, container_name: str, parent=None):
        super().__init__("convert-model", job_function, parent)
        self.runtime = runtime
        self.container_name = container_name

    def cancel(self) -> None:
        super().cancel()
        try:
            self.runtime.remove_container(self.container_name, force=True)
        except Exception:
            pass
