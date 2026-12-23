"""Download-first model registry and per-task active selection for vii-inference.

Manages local model assets under ``~/.cache/vii/models/<model_key>/``
(configurable via ``VII_MODELS_DIR``) and persists the active model per task in
``~/.config/vii/inference_state.json``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from assistant.model_configs import (
    DEFAULT_ASR_MODEL_KEY,
    MANAGED_MODEL_SPECS,
    get_managed_model_specs,
)
from assistant.paths import (
    CACHE_DIR,
    CONFIG_DIR,
    resolve_legacy_cache_dir,
    resolve_legacy_config_dir,
)

log = logging.getLogger(__name__)

DEFAULT_MODELS_CACHE_DIR = CACHE_DIR / "models"
DEFAULT_INFERENCE_STATE_FILE = CONFIG_DIR / "inference_state.json"
_CHUNK_SIZE = 256 * 1024  # 256 KiB


class ModelRegistryError(RuntimeError):
    """Base error for model registry operations."""


class ModelNotFoundError(ModelRegistryError):
    """Raised when a model key is unknown."""


class ModelNotDownloadedError(ModelRegistryError):
    """Raised when activating a model that has not been downloaded yet."""


class ModelConflictError(ModelRegistryError):
    """Raised on conflicting lifecycle operations (e.g. deleting an active model)."""


class _DownloadCancelled(Exception):
    """Internal sentinel raised when a download job is cancelled."""


@dataclass
class _DownloadJob:
    model_key: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    downloaded_bytes: int = 0
    total_bytes: int = 0
    current_file: str = ""
    error_message: str | None = None
    active: bool = True


FileDownloader = Callable[
    [str, str, Path, threading.Event, Callable[[int, int | None], None]], None
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _hf_resolve_url_and_headers(
    repo_id: str, filename: str
) -> tuple[str, dict[str, str]]:
    """Build Hugging Face download URL and headers with optional huggingface_hub."""
    try:
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers

        return hf_hub_url(repo_id=repo_id, filename=filename), dict(build_hf_headers())
    except ImportError:
        from urllib.parse import quote

        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        safe_file = quote(filename.lstrip("/"), safe="/")
        url = f"{endpoint}/{repo_id}/resolve/main/{safe_file}"
        headers: dict[str, str] = {"User-Agent": "vii-assistant"}
        token = (
            os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        ).strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return url, headers


def _default_hf_file_sizes(repo_id: str, files: list[str]) -> dict[str, int]:
    """Best-effort fetch of exact byte sizes for a Hugging Face repo's files."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True)
        wanted = set(files)
        sizes: dict[str, int] = {}
        for sibling in info.siblings or []:
            if sibling.rfilename in wanted and sibling.size:
                sizes[sibling.rfilename] = int(sibling.size)
        return sizes
    except ImportError:
        sizes = {}
        timeout = httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0)
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                for filename in files:
                    url, headers = _hf_resolve_url_and_headers(repo_id, filename)
                    resp = client.head(url, headers=headers)
                    if resp.status_code < 400:
                        raw_len = resp.headers.get("content-length")
                        if raw_len and raw_len.isdigit():
                            sizes[filename] = int(raw_len)
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not fetch HF sizes via httpx for %s: %s", repo_id, exc)
        return sizes
    except Exception as exc:  # noqa: BLE001
        log.debug("Could not fetch HF metadata for %s: %s", repo_id, exc)
        return {}


def _default_download_hf_file(
    repo_id: str,
    filename: str,
    dest_path: Path,
    cancel_event: threading.Event,
    on_bytes: Callable[[int, int | None], None],
) -> None:
    """Stream one file from Hugging Face Hub to *dest_path* with cancellation."""
    url, headers = _hf_resolve_url_and_headers(repo_id, filename)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    timeout = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code in (401, 403):
                raise ModelRegistryError(
                    f"Hugging Face authentication required for {repo_id!r}. "
                    "Set HF_TOKEN on the inference server and retry."
                )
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


class ModelRegistryService:
    """Manages model downloads, local cache detection, and active-per-task state."""

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        state_file: Path | str | None = None,
        legacy_models_dir: Path | str | None = None,
        legacy_state_file: Path | str | None = None,
        specs: dict[str, dict[str, Any]] | None = None,
        file_downloader: FileDownloader | None = None,
        file_sizes_fetcher: Callable[[str, list[str]], dict[str, int]] | None = None,
        verify_checksums: bool = True,
    ) -> None:
        env_models_dir = os.environ.get("VII_MODELS_DIR")
        self._models_dir = Path(
            models_dir or env_models_dir or DEFAULT_MODELS_CACHE_DIR
        )
        self._state_file = Path(state_file or DEFAULT_INFERENCE_STATE_FILE)

        # Only auto-migrate from the pre-consolidation `vii-assistant` namespace
        # when using default (non-overridden) paths, or when explicitly passed.
        if legacy_models_dir is not None:
            self._legacy_models_dir: Path | None = Path(legacy_models_dir)
        elif (
            models_dir is None
            and not env_models_dir
            and not os.environ.get("VII_CACHE_DIR", "").strip()
        ):
            candidate = resolve_legacy_cache_dir() / "models"
            self._legacy_models_dir = (
                candidate if candidate != self._models_dir else None
            )
        else:
            self._legacy_models_dir = None

        if legacy_state_file is not None:
            self._legacy_state_file: Path | None = Path(legacy_state_file)
        elif state_file is None and not os.environ.get("VII_CONFIG_DIR", "").strip():
            candidate = resolve_legacy_config_dir() / "inference_state.json"
            self._legacy_state_file = (
                candidate if candidate != self._state_file else None
            )
        else:
            self._legacy_state_file = None

        self._specs: dict[str, dict[str, Any]] = (
            dict(specs) if specs is not None else dict(MANAGED_MODEL_SPECS)
        )
        self._file_downloader: FileDownloader = (
            file_downloader or _default_download_hf_file
        )
        self._file_sizes_fetcher = file_sizes_fetcher or _default_hf_file_sizes
        self._verify_checksums = verify_checksums

        self._lock = threading.Lock()
        self._jobs: dict[str, _DownloadJob] = {}
        self._download_errors: dict[str, str] = {}
        # Maps task -> explicitly chosen model_key (or None when explicitly unloaded).
        # Absence of a task key means "no explicit user choice recorded yet", allowing
        # lazy fallback to an already-cached default (e.g. Parakeet provisioned later).
        self._explicit_active_by_task: dict[str, str | None] = {}
        self._migrate_legacy_models()
        self._load_persisted_state()

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def get_spec(self, model_key: str) -> dict[str, Any]:
        spec = self._specs.get(model_key)
        if spec is None:
            raise ModelNotFoundError(f"Unknown model key: {model_key}")
        return spec

    def model_dir(self, model_key: str) -> Path:
        self.get_spec(model_key)
        return self._models_dir / model_key

    def is_downloaded(self, model_key: str) -> bool:
        spec = self.get_spec(model_key)
        target_dir = self._models_dir / model_key
        if not target_dir.exists():
            return False
        files = spec.get("files") or []
        if not files:
            return any(target_dir.iterdir())
        for rel in files:
            fp = target_dir / rel
            try:
                if not fp.is_file() or fp.stat().st_size <= 0:
                    return False
            except OSError:
                return False
        return True

    def disk_size_bytes(self, model_key: str) -> int:
        if not self.is_downloaded(model_key):
            return 0
        spec = self.get_spec(model_key)
        target_dir = self._models_dir / model_key
        total = 0
        for rel in spec.get("files") or []:
            try:
                total += (target_dir / rel).stat().st_size
            except OSError:
                pass
        return total

    # ── Active model per task ────────────────────────────────────

    def _resolve_active_model_locked(self, task: str) -> str | None:
        if task in self._explicit_active_by_task:
            active = self._explicit_active_by_task[task]
            if active is not None and not self.is_downloaded(active):
                return None
            return active

        # No explicit selection persisted yet: prefer the task's default if cached
        # (preserves legacy workflows that provision Parakeet after server startup).
        if (
            task == "asr"
            and DEFAULT_ASR_MODEL_KEY in self._specs
            and self.is_downloaded(DEFAULT_ASR_MODEL_KEY)
        ):
            return DEFAULT_ASR_MODEL_KEY
        return None

    def get_active_model(self, task: str) -> str | None:
        with self._lock:
            return self._resolve_active_model_locked(task)

    def set_active_model(self, task: str, model_key: str | None) -> str | None:
        """Persist the active model for *task*. Requires the model to be downloaded."""
        if model_key is not None:
            spec = self.get_spec(model_key)
            if spec.get("task") != task:
                raise ModelRegistryError(
                    f"Model {model_key!r} belongs to task {spec.get('task')!r}, not {task!r}"
                )
            if not self.is_downloaded(model_key):
                raise ModelNotDownloadedError(
                    f"Model {model_key!r} must be downloaded before activating"
                )
        with self._lock:
            self._explicit_active_by_task[task] = model_key
            self._save_persisted_state_locked()
        return model_key

    def _migrate_legacy_models(self) -> None:
        """Move cached model dirs from pre-consolidation ``~/.cache/vii-assistant/models``."""
        legacy_dir = self._legacy_models_dir
        if legacy_dir is None or not legacy_dir.is_dir():
            return
        try:
            entries = list(legacy_dir.iterdir())
        except OSError as exc:
            log.warning("Failed scanning legacy models dir %s: %s", legacy_dir, exc)
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            dest = self._models_dir / entry.name
            if dest.exists() or dest.is_symlink():
                continue
            try:
                self._models_dir.mkdir(parents=True, exist_ok=True)
                try:
                    entry.rename(dest)
                except OSError:
                    if entry.is_symlink():
                        dest.symlink_to(os.readlink(entry))
                        entry.unlink()
                    else:
                        shutil.move(str(entry), str(dest))
                log.info("Migrated legacy model cache %s -> %s", entry, dest)
            except OSError as exc:
                log.warning(
                    "Failed migrating legacy model cache %s -> %s: %s", entry, dest, exc
                )

    def _load_persisted_state(self) -> None:
        source_file = self._state_file
        migrated_from_legacy = False
        if not source_file.is_file():
            if (
                self._legacy_state_file is not None
                and self._legacy_state_file.is_file()
            ):
                source_file = self._legacy_state_file
                migrated_from_legacy = True
            else:
                return
        try:
            raw = json.loads(source_file.read_text(encoding="utf-8"))
            active_map = raw.get("active") if isinstance(raw, dict) else None
            if isinstance(active_map, dict):
                for task, key in active_map.items():
                    if not isinstance(task, str):
                        continue
                    if key is None:
                        self._explicit_active_by_task[task] = None
                    elif isinstance(key, str) and key in self._specs:
                        self._explicit_active_by_task[task] = (
                            key if self.is_downloaded(key) else None
                        )
            if migrated_from_legacy:
                self._save_persisted_state_locked()
                log.info(
                    "Migrated legacy inference state %s -> %s",
                    source_file,
                    self._state_file,
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to load inference state %s: %s", source_file, exc)

    def _save_persisted_state_locked(self) -> None:
        payload = {"active": dict(self._explicit_active_by_task)}
        tmp_path: str | None = None
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp_path = tempfile.mkstemp(
                dir=self._state_file.parent, prefix=".inference_state.", suffix=".tmp"
            )
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2)
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.replace(tmp_path, self._state_file)
            tmp_path = None
        except OSError as exc:
            log.warning(
                "Failed to persist inference state %s: %s", self._state_file, exc
            )
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    # ── Downloads & deletion ─────────────────────────────────────

    def start_download(self, model_key: str) -> dict[str, Any]:
        """Start an asynchronous download for *model_key* (idempotent)."""
        spec = self.get_spec(model_key)
        with self._lock:
            existing = self._jobs.get(model_key)
            if existing is not None and existing.active:
                return self._format_model_entry_locked(model_key)
            if self.is_downloaded(model_key):
                self._download_errors.pop(model_key, None)
                return self._format_model_entry_locked(model_key)
            job = _DownloadJob(model_key=model_key)
            self._jobs[model_key] = job
            self._download_errors.pop(model_key, None)

        thread = threading.Thread(
            target=self._run_download_worker,
            args=(model_key, spec, job),
            name=f"vii-dl-{model_key}",
            daemon=True,
        )
        thread.start()
        return self.get_model_status(model_key)

    def _run_download_worker(
        self, model_key: str, spec: dict[str, Any], job: _DownloadJob
    ) -> None:
        repo_id = str(spec["repo_id"])
        files = list(spec.get("files") or [])
        file_repos: dict[str, str] = dict(spec.get("file_repos") or {})
        expected_hashes: dict[str, str] = (
            dict(spec.get("sha256") or {}) if self._verify_checksums else {}
        )
        target_dir = self._models_dir / model_key
        staging_dir: Path | None = None

        try:
            self._models_dir.mkdir(parents=True, exist_ok=True)
            # Fresh private staging directory per job prevents symlink pre-planting.
            staging_dir = Path(
                tempfile.mkdtemp(dir=self._models_dir, prefix=f".{model_key}.dl.")
            )

            files_by_repo: dict[str, list[str]] = {}
            for filename in files:
                src_repo = file_repos.get(filename, repo_id)
                files_by_repo.setdefault(src_repo, []).append(filename)

            known_sizes: dict[str, int] = {}
            for src_repo, repo_files in files_by_repo.items():
                known_sizes.update(self._file_sizes_fetcher(src_repo, repo_files))
            with self._lock:
                job.total_bytes = sum(known_sizes.values())

            for filename in files:
                if job.cancel_event.is_set():
                    raise _DownloadCancelled()
                src_repo = file_repos.get(filename, repo_id)
                with self._lock:
                    job.current_file = filename
                file_known_size = known_sizes.get(filename)

                def _on_bytes(
                    delta: int,
                    content_len: int | None,
                    _known: int | None = file_known_size,
                ) -> None:
                    with self._lock:
                        if content_len is not None and _known is None:
                            job.total_bytes += content_len
                        job.downloaded_bytes += delta

                dest_file = staging_dir / filename
                self._file_downloader(
                    src_repo,
                    filename,
                    dest_file,
                    job.cancel_event,
                    _on_bytes,
                )

                expected_sha = expected_hashes.get(filename)
                if expected_sha:
                    actual_sha = _sha256_file(dest_file)
                    if actual_sha != expected_sha.lower():
                        raise ModelRegistryError(
                            f"Checksum mismatch for {filename}: "
                            f"expected {expected_sha[:12]}…, got {actual_sha[:12]}…"
                        )

            # Serialize final cancellation check and atomic publish with cancel_download().
            with self._lock:
                if job.cancel_event.is_set():
                    raise _DownloadCancelled()
                if target_dir.is_symlink():
                    target_dir.unlink()
                elif target_dir.exists():
                    shutil.rmtree(target_dir)
                staging_dir.replace(target_dir)
                staging_dir = None
            log.info("Model %s downloaded to %s", model_key, target_dir)
        except _DownloadCancelled:
            log.info("Download cancelled for model %s", model_key)
        except Exception as exc:  # noqa: BLE001
            log.error("Download failed for model %s: %s", model_key, exc)
            with self._lock:
                self._download_errors[model_key] = str(exc)
        finally:
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            with self._lock:
                job.active = False
                if self._jobs.get(model_key) is job:
                    self._jobs.pop(model_key, None)

    def cancel_download(self, model_key: str) -> dict[str, Any]:
        """Signal cooperative cancellation for an active download."""
        self.get_spec(model_key)
        with self._lock:
            job = self._jobs.get(model_key)
            if job is not None and job.active:
                job.cancel_event.set()
        return self.get_model_status(model_key)

    def delete_model(self, model_key: str, *, force: bool = False) -> dict[str, Any]:
        """Delete a model's local files (or unlink symlink if symlinked)."""
        spec = self.get_spec(model_key)
        task = str(spec.get("task", ""))
        with self._lock:
            job = self._jobs.get(model_key)
            if job is not None and job.active:
                raise ModelConflictError(
                    f"Cannot delete {model_key!r} while download is in progress"
                )
            if self._resolve_active_model_locked(task) == model_key:
                if not force:
                    raise ModelConflictError(
                        f"Cannot delete active model {model_key!r}; deactivate it first"
                    )
                self._explicit_active_by_task[task] = None
                self._save_persisted_state_locked()
            self._download_errors.pop(model_key, None)

            target_dir = self._models_dir / model_key
            if target_dir.is_symlink():
                target_dir.unlink()
            elif target_dir.exists():
                shutil.rmtree(target_dir)
        return self.get_model_status(model_key)

    async def wait_for_download(self, model_key: str, *, timeout: float = 30.0) -> None:
        """Async helper (mainly for tests) waiting until *model_key* finishes downloading."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            with self._lock:
                job = self._jobs.get(model_key)
                if job is None or not job.active:
                    return
            await asyncio.sleep(0.02)
        raise TimeoutError(f"Download for {model_key!r} did not finish in {timeout}s")

    # ── Status snapshots ─────────────────────────────────────────

    def _format_model_entry_locked(
        self,
        model_key: str,
        *,
        runtime_state: str | None = None,
        runtime_error: str | None = None,
    ) -> dict[str, Any]:
        spec = self._specs[model_key]
        task = str(spec.get("task", ""))
        job = self._jobs.get(model_key)
        downloaded = self.is_downloaded(model_key)
        download_error = self._download_errors.get(model_key)

        if job is not None and job.active:
            download_state = "downloading"
            progress = (
                min(1.0, job.downloaded_bytes / job.total_bytes)
                if job.total_bytes > 0
                else 0.0
            )
            dl_bytes = job.downloaded_bytes
            total_bytes = job.total_bytes
            current_file = job.current_file
        elif downloaded:
            download_state = "downloaded"
            progress = 1.0
            dl_bytes = self.disk_size_bytes(model_key)
            total_bytes = dl_bytes
            current_file = ""
        elif download_error:
            download_state = "error"
            progress = 0.0
            dl_bytes = 0
            total_bytes = 0
            current_file = ""
        else:
            download_state = "not_downloaded"
            progress = 0.0
            dl_bytes = 0
            total_bytes = 0
            current_file = ""

        is_active = self._resolve_active_model_locked(task) == model_key and downloaded
        return {
            "key": model_key,
            "task": task,
            "display_name": spec.get("display_name", model_key),
            "backend": spec.get("backend", ""),
            "repo_id": spec.get("repo_id", ""),
            "approx_size_mb": int(spec.get("approx_size_mb", 0)),
            "disk_size_bytes": self.disk_size_bytes(model_key) if downloaded else 0,
            "languages": spec.get("languages", ""),
            "description": spec.get("description", ""),
            "download_state": download_state,
            "download_progress": round(progress, 4),
            "downloaded_bytes": dl_bytes,
            "total_bytes": total_bytes,
            "current_file": current_file,
            "download_error": download_error or "",
            "active": is_active,
            "runtime_state": runtime_state or "unloaded",
            "runtime_error": runtime_error or "",
        }

    def get_model_status(
        self,
        model_key: str,
        *,
        runtime_state: str | None = None,
        runtime_error: str | None = None,
    ) -> dict[str, Any]:
        self.get_spec(model_key)
        with self._lock:
            return self._format_model_entry_locked(
                model_key, runtime_state=runtime_state, runtime_error=runtime_error
            )

    def list_models(
        self,
        *,
        task: str | None = None,
        runtime_by_model: dict[str, tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        specs = (
            {k: v for k, v in self._specs.items() if v.get("task") == task}
            if task is not None
            else self._specs
        )
        rt = runtime_by_model or {}
        tasks = (
            [task]
            if task is not None
            else sorted(
                {str(s.get("task")) for s in self._specs.values() if s.get("task")}
            )
        )
        with self._lock:
            models = [
                self._format_model_entry_locked(
                    key,
                    runtime_state=rt.get(key, (None, None))[0],
                    runtime_error=rt.get(key, (None, None))[1],
                )
                for key in specs
            ]
            active_map = {t: self._resolve_active_model_locked(t) for t in tasks}
            downloading_count = sum(1 for j in self._jobs.values() if j.active)

        return {
            "status": "ok",
            "models": models,
            "active": active_map,
            "downloading_count": downloading_count,
        }


__all__ = [
    "DEFAULT_INFERENCE_STATE_FILE",
    "DEFAULT_MODELS_CACHE_DIR",
    "ModelConflictError",
    "ModelNotDownloadedError",
    "ModelNotFoundError",
    "ModelRegistryError",
    "ModelRegistryService",
    "get_managed_model_specs",
]
