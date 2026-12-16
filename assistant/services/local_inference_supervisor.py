"""Supervises a built-in local vii-inference child process when no remote URL is configured."""

from __future__ import annotations

import atexit
import io
import logging
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_LOCAL_INFERENCE_HOST = "127.0.0.1"
DEFAULT_LOCAL_INFERENCE_PORT = 8008


def _pick_local_port(host: str, preferred_port: int) -> int:
    """Return *preferred_port* if bindable on *host*, otherwise an ephemeral free port."""
    for candidate in (preferred_port, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
            except OSError:
                if candidate == 0:
                    raise
                continue
            return int(sock.getsockname()[1])
    raise RuntimeError(f"Could not allocate local port on {host}")


class _WindowsJobHandle:
    """Win32 Job Object with KILL_ON_JOB_CLOSE so child + llama-server never orphan."""

    def __init__(self) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [
                wintypes.HANDLE,
                wintypes.HANDLE,
            ]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            class _BasicLimitInfo(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _IoCounters(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _ExtendedLimitInfo(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BasicLimitInfo),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _ExtendedLimitInfo()
            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
            info.BasicLimitInformation.LimitFlags = 0x2000
            # JobObjectExtendedLimitInformation = 9
            if not kernel32.SetInformationJobObject(
                job, 9, ctypes.byref(info), ctypes.sizeof(info)
            ):
                kernel32.CloseHandle(job)
                return
            self._kernel32 = kernel32
            self._handle = int(job)
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not create Windows Job Object: %s", exc)
            self._handle = None

    def assign(self, proc: subprocess.Popen[Any]) -> None:
        if self._handle is None or sys.platform != "win32":
            return
        proc_handle = getattr(proc, "_handle", None)
        if proc_handle is None:
            return
        try:
            self._kernel32.AssignProcessToJobObject(self._handle, int(proc_handle))
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not assign child PID %s to Job Object: %s", proc.pid, exc)

    def close(self) -> None:
        if self._handle is None:
            return
        try:
            self._kernel32.CloseHandle(self._handle)
        except Exception:  # noqa: BLE001
            pass
        self._handle = None


class LocalInferenceSupervisor:
    """Starts and stops an app-owned local ``vii-inference`` child process."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_LOCAL_INFERENCE_HOST,
        preferred_port: int = DEFAULT_LOCAL_INFERENCE_PORT,
        log_path: Path | None = None,
        spawn_fn: Callable[..., subprocess.Popen[Any]] | None = None,
        port_picker: Callable[[str, int], int] | None = None,
    ) -> None:
        self._host = host
        self._preferred_port = preferred_port
        self._log_path = log_path
        self._spawn_fn = spawn_fn or subprocess.Popen
        self._port_picker = port_picker or _pick_local_port
        self._process: subprocess.Popen[Any] | None = None
        self._log_file: io.BufferedWriter | None = None
        self._job: _WindowsJobHandle | None = None
        self._base_url: str | None = None
        atexit.register(self.stop)

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def base_url(self) -> str | None:
        return self._base_url if self.is_running else None

    def _build_command(self, port: int) -> list[str]:
        if getattr(sys, "frozen", False):
            return [
                sys.executable,
                "--inference-server",
                "--inference-host",
                self._host,
                "--inference-port",
                str(port),
            ]
        return [
            sys.executable,
            "-m",
            "assistant.inference.server",
            "--host",
            self._host,
            "--port",
            str(port),
        ]

    def ensure_started(self) -> str:
        """Start the local inference server if not already running and return its URL."""
        if self.is_running and self._base_url is not None:
            return self._base_url

        self.stop()
        port = self._port_picker(self._host, self._preferred_port)
        cmd = self._build_command(port)
        popen_kwargs: dict[str, Any] = {}

        if self._log_path is not None:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_file = open(self._log_path, "ab")
                popen_kwargs["stdout"] = self._log_file
                popen_kwargs["stderr"] = subprocess.STDOUT
            except OSError as exc:
                log.warning(
                    "Could not open local inference log %s: %s", self._log_path, exc
                )
                popen_kwargs["stdout"] = subprocess.DEVNULL
                popen_kwargs["stderr"] = subprocess.DEVNULL
        else:
            popen_kwargs["stdout"] = subprocess.DEVNULL
            popen_kwargs["stderr"] = subprocess.DEVNULL

        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        log.info("Starting local inference server: %s", " ".join(cmd))
        proc = self._spawn_fn(cmd, **popen_kwargs)
        self._process = proc
        self._base_url = f"http://{self._host}:{port}"

        if sys.platform == "win32":
            self._job = _WindowsJobHandle()
            self._job.assign(proc)

        return self._base_url

    def stop(self) -> None:
        """Stop the local inference server and any child processes it spawned."""
        proc = self._process
        self._process = None
        self._base_url = None

        if proc is not None and proc.poll() is None:
            log.info("Stopping local inference server (PID %s)", proc.pid)
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("Error stopping local inference server: %s", exc)

        if self._job is not None:
            self._job.close()
            self._job = None

        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
