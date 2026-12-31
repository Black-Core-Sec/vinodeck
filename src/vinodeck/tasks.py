"""Background jobs and a small task registry for console output and progress."""
from __future__ import annotations

import os
import re
import subprocess
import threading
from typing import Callable

from PySide6.QtCore import QObject, QThread, Signal

from .i18n import tr
from .util import command_preview


class TaskCancelled(RuntimeError):
    pass


class Task(QThread):
    """Runs ``job(task)`` on a worker thread. The job reports through task.write()/progress().

    ``job`` returns a result on success or raises an exception; the exception message becomes the failure.
    """

    message = Signal(str, str)
    progress = Signal(int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, title: str, job: Callable[["Task"], object], parent: QObject | None = None):
        super().__init__(parent)
        self.title = title
        self.job = job
        self.result = None
        self.error: str | None = None
        self._cancel = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()

    # --- called by jobs (worker thread) ---------------------------------------
    def write(self, text: str, level: str = "info") -> None:
        self.message.emit(str(text), level)

    def info(self, text: str) -> None:
        self.write(text, "info")

    def head(self, text: str) -> None:
        self.write(text, "head")

    def ok(self, text: str) -> None:
        self.write(text, "ok")

    def warn(self, text: str) -> None:
        self.write(text, "warn")

    def err(self, text: str) -> None:
        self.write(text, "err")

    def cmd(self, text: str) -> None:
        self.write(text, "cmd")

    def set_progress(self, value: int) -> None:
        self.progress.emit(max(0, min(100, int(value))))

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def cancel_event(self) -> threading.Event:
        """The threading.Event set by cancel(); passed to helpers such as wait_for_ready()."""
        return self._cancel

    def cancel(self) -> None:
        """Ask the job to stop and terminate the subprocess it is waiting on, if any."""
        self._cancel.set()
        with self._proc_lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    # --- subprocess helper (worker thread) ------------------------------------
    def run_cmd(self, cmd: list[str], *, on_line: Callable[[str], None] | None = None,
                display: str | None = None, env: dict | None = None, cwd: str | None = None) -> int:
        """Run a command, streaming merged stdout/stderr line by line (split on \\n and \\r)."""
        if display:
            self.cmd("$ " + display)
        elif on_line is None:
            self.cmd("$ " + command_preview(cmd))
        run_env = dict(os.environ)
        run_env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        run_env.setdefault("DO_NOT_TRACK", "1")
        if env:
            run_env.update(env)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    cwd=cwd, env=run_env, bufsize=0)
        except OSError as exc:
            self.err(tr("Could not start {command}: {error}").format(command=cmd[0], error=exc))
            return 127
        with self._proc_lock:
            self._proc = proc
        if self._cancel.is_set():
            try:
                proc.terminate()
            except OSError:
                pass
        buffer = ""
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while True:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                buffer += chunk.decode("utf-8", errors="replace")
                parts = re.split(r"[\r\n]+", buffer)
                buffer = parts.pop()
                for line in parts:
                    self._emit_line(line, on_line)
                if len(buffer) > 8192:
                    self._emit_line(buffer, on_line)
                    buffer = ""
            if buffer:
                self._emit_line(buffer, on_line)
        finally:
            try:
                proc.stdout.close()  # type: ignore[union-attr]
            except Exception:
                pass
            rc = proc.wait()
            with self._proc_lock:
                self._proc = None
        if self._cancel.is_set():
            return -15
        return rc

    def _emit_line(self, line: str, on_line: Callable[[str], None] | None) -> None:
        text = line.rstrip()
        if not text:
            return
        if on_line is not None:
            on_line(text)
        else:
            self.write(text, "info")

    # --- QThread --------------------------------------------------------------
    def run(self) -> None:  # noqa: D401
        try:
            self.result = self.job(self)
        except Exception as exc:  # surface every job failure in the UI
            self.error = str(exc) or exc.__class__.__name__
            self.failed.emit(self.error)
            return
        if self._cancel.is_set():
            self.error = tr("Cancelled")
            self.failed.emit(self.error)
            return
        self.succeeded.emit(self.result)


class TaskCenter(QObject):
    """Owns running tasks; pages use it to register jobs and update themselves when a job ends."""

    started = Signal(object)
    finished = Signal(object, bool)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.tasks: list[Task] = []

    def run(self, task: Task) -> Task:
        task.finished.connect(lambda t=task: self._on_finished(t))
        self.tasks.append(task)
        self.started.emit(task)
        task.start()
        return task

    def _on_finished(self, task: Task) -> None:
        if task in self.tasks:
            self.tasks.remove(task)
        ok = task.error is None
        self.finished.emit(task, ok)

    def is_running(self, title: str | None = None) -> bool:
        if title is None:
            return bool(self.tasks)
        return any(task.title == title and task.isRunning() for task in self.tasks)

    def find(self, title: str) -> Task | None:
        return next((task for task in self.tasks if task.title == title), None)

    def cancel(self, task: Task) -> None:
        if task in self.tasks:
            task.cancel()

    def shutdown(self, wait_ms: int = 2500) -> None:
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        for task in tasks:
            task.wait(wait_ms)
