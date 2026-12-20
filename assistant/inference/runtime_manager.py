"""Runtime binary manager for vii-inference (e.g. Windows Vulkan llama-server).

On Windows, downloads and verifies a pinned official ``llama.cpp`` Vulkan
release zip into a local runtime directory with streaming progress and
cooperative cancellation.

On Linux/macOS, ``llama-server`` is expected as a system package on ``PATH``;
this service reports installation status and an informational hint instead of
downloading binaries.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

_CHUNK_SIZE = 256 * 1024  # 256 KiB

LLAMA_SERVER_RUNTIME_NAME = "llama-server"

LLAMA_SERVER_WIN_VULKAN_SPEC: dict[str, Any] = {
    "version": "b13385",
    "backend": "vulkan",
    "asset_name": "llama-b13385-bin-win-vulkan-x64.zip",
    "url": (
        "https://github.com/ggml-org/llama.cpp/releases/download/"
        "b13385/llama-b13385-bin-win-vulkan-x64.zip"
    ),
    "sha256": "ac22c05456292832788abea7e6f904e540d4dd3051be223dee4287c86ba3916e",
    "approx_size_mb": 30,
    "executable": "llama-server.exe",
}

LINUX_INSTALL_HINT = (
    "Install llama.cpp via your system package manager so 'llama-server' is on PATH."
)


class RuntimeManagerError(RuntimeError):
    """Base error for runtime manager operations."""


class RuntimeNotFoundError(RuntimeManagerError):
    """Raised when a runtime key is unknown."""


class RuntimeUnsupportedError(RuntimeManagerError):
    """Raised when a lifecycle action is not supported on the current platform."""


class RuntimeConflictError(RuntimeManagerError):
    """Raised on conflicting operations (e.g. deleting while downloading or in use)."""


class _DownloadCancelled(Exception):
    """Internal sentinel raised when a download is cancelled."""


@dataclass
class _RuntimeDownloadJob:
    cancel_event: threading.Event = field(default_factory=threading.Event)
    downloaded_bytes: int = 0
    total_bytes: int = 0
    active: bool = True


ArchiveDownloader = Callable[
    [str, Path, threading.Event, Callable[[int, int | None], None]], None
]


def default_runtimes_dir(platform: str | None = None) -> Path:
    """Return the default managed runtimes directory for the given platform."""
    from assistant.paths import APP_NAMESPACE, resolve_cache_dir

    env_dir = os.environ.get("VII_RUNTIMES_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    plat = platform or sys.platform
    if plat == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / APP_NAMESPACE / "runtimes"
    return resolve_cache_dir(plat) / "runtimes"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _default_download_archive(
    url: str,
    dest_path: Path,
    cancel_event: threading.Event,
    on_bytes: Callable[[int, int | None], None],
) -> None:
    """Stream an archive from *url* to *dest_path* with cancellation."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0)
    headers = {"User-Agent": "vii-assistant"}
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        with client.stream("GET", url, headers=headers) as resp:
            resp.raise_for_status()
            raw_len = resp.headers.get("content-length")
            content_len = int(raw_len) if raw_len and raw_len.isdigit() else None
            on_bytes(0, content_len)
            with dest_path.open("wb") as fh:
                for chunk in resp.iter_bytes(_CHUNK_SIZE):
                    if cancel_event.is_set():
                        raise _DownloadCancelled()
                    if not chunk:
                        continue
                    fh.write(chunk)
                    on_bytes(len(chunk), None)


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive into *dest_dir*, rejecting path traversal entries."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            member_path = (dest_resolved / info.filename).resolve()
            if (
                member_path != dest_resolved
                and dest_resolved not in member_path.parents
            ):
                raise RuntimeManagerError(
                    f"Refusing to extract unsafe archive member: {info.filename!r}"
                )
            if info.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
                continue
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, member_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)


def _find_extracted_executable(root: Path, executable_name: str) -> Path | None:
    """Locate *executable_name* at *root* or within a nested extracted folder."""
    direct = root / executable_name
    if direct.is_file():
        return direct
    for candidate in sorted(root.rglob(executable_name)):
        if candidate.is_file():
            return candidate
    return None


class LlamaRuntimeManager:
    """Manages discovery, download, and removal of the ``llama-server`` runtime."""

    def __init__(
        self,
        *,
        runtimes_dir: Path | str | None = None,
        platform: str | None = None,
        spec: dict[str, Any] | None = None,
        archive_downloader: ArchiveDownloader | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        verify_checksum: bool = True,
    ) -> None:
        self._platform = platform or sys.platform
        self._runtimes_dir = Path(
            runtimes_dir
            if runtimes_dir is not None
            else default_runtimes_dir(self._platform)
        )
        self._spec: dict[str, Any] = dict(spec or LLAMA_SERVER_WIN_VULKAN_SPEC)
        self._archive_downloader: ArchiveDownloader = (
            archive_downloader or _default_download_archive
        )
        self._which = which_fn or shutil.which
        self._verify_checksum = verify_checksum

        self._lock = threading.Lock()
        self._job: _RuntimeDownloadJob | None = None
        self._download_error: str = ""

    @property
    def downloadable(self) -> bool:
        return self._platform == "win32"

    @property
    def install_dir(self) -> Path:
        return self._runtimes_dir / LLAMA_SERVER_RUNTIME_NAME

    @property
    def _executable_name(self) -> str:
        if self._platform == "win32":
            return str(self._spec.get("executable") or "llama-server.exe")
        return "llama-server"

    def _managed_executable_path(self) -> Path | None:
        if not self.downloadable:
            return None
        candidate = self.install_dir / self._executable_name
        if candidate.is_file():
            return candidate
        return None

    def _read_manifest(self) -> dict[str, Any]:
        manifest_path = self.install_dir / "manifest.json"
        if not manifest_path.is_file():
            return {}
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def resolve_executable(self) -> str | None:
        """Return the executable path for ``llama-server`` (managed first, then PATH)."""
        managed = self._managed_executable_path()
        if managed is not None:
            return str(managed)
        return self._which("llama-server")

    def missing_executable_message(self) -> str:
        if self.downloadable:
            return (
                "llama-server is not installed. "
                "Download the Vulkan runtime in Settings -> Models."
            )
        return f"llama-server was not found on PATH. {LINUX_INSTALL_HINT}"

    def is_downloading(self) -> bool:
        with self._lock:
            return self._job is not None and self._job.active

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._format_status_locked()

    def _format_status_locked(self) -> dict[str, Any]:
        managed_exe = self._managed_executable_path()
        system_exe = None if managed_exe is not None else self._which("llama-server")
        job = self._job

        if job is not None and job.active:
            state = "downloading"
            progress = (
                min(1.0, job.downloaded_bytes / job.total_bytes)
                if job.total_bytes > 0
                else 0.0
            )
            dl_bytes = job.downloaded_bytes
            total_bytes = job.total_bytes
            error_msg = ""
        elif managed_exe is not None:
            state = "installed"
            progress = 1.0
            dl_bytes = 0
            total_bytes = 0
            error_msg = ""
        elif system_exe is not None:
            state = "installed"
            progress = 1.0
            dl_bytes = 0
            total_bytes = 0
            error_msg = ""
        elif self._download_error:
            state = "error"
            progress = 0.0
            dl_bytes = 0
            total_bytes = 0
            error_msg = self._download_error
        else:
            state = "not_installed"
            progress = 0.0
            dl_bytes = 0
            total_bytes = 0
            error_msg = ""

        if managed_exe is not None:
            source = "managed"
            exe_path: str | None = str(managed_exe)
            manifest = self._read_manifest()
            installed_version = manifest.get("version") or self._spec.get("version")
        elif system_exe is not None:
            source = "system"
            exe_path = system_exe
            installed_version = None
        else:
            source = "none"
            exe_path = None
            installed_version = None

        return {
            "name": LLAMA_SERVER_RUNTIME_NAME,
            "platform": self._platform,
            "downloadable": self.downloadable,
            "state": state,
            "source": source,
            "version": str(self._spec.get("version", "")),
            "installed_version": installed_version,
            "backend": (
                str(self._spec.get("backend", "vulkan"))
                if self.downloadable
                else "system"
            ),
            "executable_path": exe_path,
            "approx_size_mb": (
                int(self._spec.get("approx_size_mb", 0)) if self.downloadable else 0
            ),
            "downloaded_bytes": dl_bytes,
            "total_bytes": total_bytes,
            "download_progress": progress,
            "error_message": error_msg,
            "install_hint": "" if self.downloadable else LINUX_INSTALL_HINT,
        }

    def start_download(self) -> dict[str, Any]:
        """Begin asynchronous Windows Vulkan ``llama-server`` download (idempotent)."""
        if not self.downloadable:
            raise RuntimeUnsupportedError(
                f"Automatic llama-server download is only supported on Windows. "
                f"{LINUX_INSTALL_HINT}"
            )
        with self._lock:
            if self._job is not None and self._job.active:
                return self._format_status_locked()
            if self._managed_executable_path() is not None:
                self._download_error = ""
                return self._format_status_locked()
            job = _RuntimeDownloadJob()
            self._job = job
            self._download_error = ""

        thread = threading.Thread(
            target=self._run_download_worker,
            args=(job,),
            name="vii-dl-llama-server",
            daemon=True,
        )
        thread.start()
        return self.get_status()

    def _run_download_worker(self, job: _RuntimeDownloadJob) -> None:
        url = str(self._spec["url"])
        expected_sha = (
            str(self._spec.get("sha256") or "").strip().lower()
            if self._verify_checksum
            else ""
        )
        target_dir = self.install_dir
        staging_dir: Path | None = None

        try:
            self._runtimes_dir.mkdir(parents=True, exist_ok=True)
            staging_dir = Path(
                tempfile.mkdtemp(dir=self._runtimes_dir, prefix=".llama-server.dl.")
            )
            archive_path = staging_dir / str(
                self._spec.get("asset_name") or "llama-server.zip"
            )

            def _on_bytes(delta: int, content_len: int | None) -> None:
                with self._lock:
                    if content_len is not None and job.total_bytes == 0:
                        job.total_bytes = content_len
                    job.downloaded_bytes += delta

            self._archive_downloader(url, archive_path, job.cancel_event, _on_bytes)

            if job.cancel_event.is_set():
                raise _DownloadCancelled()

            if expected_sha:
                actual_sha = _sha256_file(archive_path)
                if actual_sha != expected_sha:
                    raise RuntimeManagerError(
                        f"Checksum mismatch for llama-server archive: "
                        f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                    )

            extract_root = staging_dir / "extracted"
            extract_root.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(archive_path, extract_root)

            exe_path = _find_extracted_executable(extract_root, self._executable_name)
            if exe_path is None:
                raise RuntimeManagerError(
                    f"Downloaded archive does not contain {self._executable_name!r}"
                )

            # Publish the folder that directly contains llama-server.exe and its DLLs.
            publish_src = exe_path.parent
            manifest = {
                "version": str(self._spec.get("version", "")),
                "backend": str(self._spec.get("backend", "vulkan")),
                "asset_name": str(self._spec.get("asset_name", "")),
                "sha256": expected_sha,
            }
            (publish_src / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            with self._lock:
                if job.cancel_event.is_set():
                    raise _DownloadCancelled()
                if target_dir.is_symlink():
                    target_dir.unlink()
                elif target_dir.exists():
                    shutil.rmtree(target_dir)
                publish_src.replace(target_dir)
            log.info("llama-server runtime installed to %s", target_dir)
        except _DownloadCancelled:
            log.info("Download cancelled for llama-server runtime")
        except Exception as exc:  # noqa: BLE001
            log.error("Download failed for llama-server runtime: %s", exc)
            with self._lock:
                self._download_error = str(exc)
        finally:
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            with self._lock:
                job.active = False
                if self._job is job:
                    self._job = None

    def cancel_download(self) -> dict[str, Any]:
        """Cancel an active download."""
        with self._lock:
            if self._job is not None and self._job.active:
                self._job.cancel_event.set()
        return self.get_status()

    def delete_runtime(self) -> dict[str, Any]:
        """Remove the managed ``llama-server`` installation."""
        if not self.downloadable:
            raise RuntimeUnsupportedError(
                "Cannot delete system-managed llama-server from Vii."
            )
        with self._lock:
            if self._job is not None and self._job.active:
                raise RuntimeConflictError(
                    "Cannot delete llama-server while download is in progress"
                )
            self._download_error = ""
            target_dir = self.install_dir
            if target_dir.is_symlink():
                target_dir.unlink()
            elif target_dir.exists():
                shutil.rmtree(target_dir)
        return self.get_status()

    async def wait_for_download(self, *, timeout: float = 30.0) -> None:
        """Async helper (primarily for tests) waiting for an active download to finish."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if not self.is_downloading():
                return
            await asyncio.sleep(0.02)
        raise TimeoutError(f"llama-server download did not finish in {timeout}s")
