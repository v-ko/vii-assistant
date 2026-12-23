"""Tests for local ONNX + llama-server inference architecture and runtime manager."""

from __future__ import annotations

import hashlib
import io
import socket
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from assistant.inference.llama_model_proxy import LlamaModelProxy
from assistant.inference.model_registry import _hf_resolve_url_and_headers
from assistant.inference.runtime_manager import (
    LINUX_INSTALL_HINT,
    LlamaRuntimeManager,
    RuntimeUnsupportedError,
    _RuntimeDownloadJob,
)
from assistant.services.local_inference_supervisor import (
    LocalInferenceSupervisor,
    _pick_local_port,
)


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _bytes_downloader(payload: bytes):
    def _download(url, dest_path, cancel_event, on_bytes):
        on_bytes(0, len(payload))
        dest_path.write_bytes(payload)
        on_bytes(len(payload), None)

    return _download


class TestLlamaRuntimeManager:
    def test_linux_status_uses_system_path_and_blocks_download(self, tmp_path):
        mgr = LlamaRuntimeManager(
            runtimes_dir=tmp_path,
            platform="linux",
            which_fn=lambda cmd: None,
        )

        status = mgr.get_status()
        assert status["downloadable"] is False
        assert status["state"] == "not_installed"
        assert status["source"] == "none"
        assert status["install_hint"] == LINUX_INSTALL_HINT
        assert mgr.resolve_executable() is None

        with pytest.raises(RuntimeUnsupportedError):
            mgr.start_download()

        mgr_found = LlamaRuntimeManager(
            runtimes_dir=tmp_path,
            platform="linux",
            which_fn=lambda cmd: "/usr/bin/llama-server",
        )
        status_found = mgr_found.get_status()
        assert status_found["state"] == "installed"
        assert status_found["source"] == "system"
        assert status_found["executable_path"] == "/usr/bin/llama-server"
        assert mgr_found.resolve_executable() == "/usr/bin/llama-server"

    def test_windows_download_verify_extract_and_delete(self, tmp_path):
        payload = _make_zip_bytes(
            {
                "nested/llama-server.exe": b"MZ-fake-llama-server",
                "nested/ggml-vulkan.dll": b"MZ-fake-vulkan-dll",
            }
        )
        sha256 = hashlib.sha256(payload).hexdigest()
        spec = {
            "version": "b-test",
            "backend": "vulkan",
            "asset_name": "llama-test-win-vulkan-x64.zip",
            "url": "https://example.invalid/llama-test.zip",
            "sha256": sha256,
            "approx_size_mb": 1,
            "executable": "llama-server.exe",
        }

        mgr = LlamaRuntimeManager(
            runtimes_dir=tmp_path,
            spec=spec,
            platform="win32",
            archive_downloader=_bytes_downloader(payload),
            which_fn=lambda cmd: None,
        )
        assert mgr.get_status()["downloadable"] is True
        assert mgr.get_status()["state"] == "not_installed"

        mgr._run_download_worker(_RuntimeDownloadJob())

        st = mgr.get_status()
        assert st["state"] == "installed"
        assert st["source"] == "managed"
        assert st["installed_version"] == "b-test"
        exe = Path(st["executable_path"])
        assert exe.is_file()
        assert (exe.parent / "ggml-vulkan.dll").is_file()
        assert mgr.resolve_executable() == str(exe)

        # Delete managed runtime
        after_delete = mgr.delete_runtime()
        assert after_delete["state"] == "not_installed"
        assert after_delete["source"] == "none"
        assert not exe.exists()

    def test_windows_rejects_bad_sha256(self, tmp_path):
        payload = _make_zip_bytes({"llama-server.exe": b"tampered"})
        spec = {
            "version": "b-bad",
            "backend": "vulkan",
            "asset_name": "llama-bad.zip",
            "url": "https://example.invalid/bad.zip",
            "sha256": "0" * 64,
            "approx_size_mb": 1,
            "executable": "llama-server.exe",
        }

        mgr = LlamaRuntimeManager(
            runtimes_dir=tmp_path,
            spec=spec,
            platform="win32",
            archive_downloader=_bytes_downloader(payload),
            which_fn=lambda cmd: None,
        )
        mgr._run_download_worker(_RuntimeDownloadJob())
        st = mgr.get_status()
        assert st["state"] == "error"
        assert "Checksum mismatch" in (st["error_message"] or "")

    def test_windows_rejects_zip_slip(self, tmp_path):
        payload = _make_zip_bytes(
            {
                "../escaped.exe": b"evil",
                "llama-server.exe": b"ok",
            }
        )
        spec = {
            "version": "b-slip",
            "backend": "vulkan",
            "asset_name": "llama-slip.zip",
            "url": "https://example.invalid/slip.zip",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "approx_size_mb": 1,
            "executable": "llama-server.exe",
        }

        mgr = LlamaRuntimeManager(
            runtimes_dir=tmp_path,
            spec=spec,
            platform="win32",
            archive_downloader=_bytes_downloader(payload),
            which_fn=lambda cmd: None,
        )
        mgr._run_download_worker(_RuntimeDownloadJob())
        st = mgr.get_status()
        assert st["state"] == "error"
        assert "unsafe archive member" in (st["error_message"] or "").lower()


class TestLlamaModelProxyResolution:
    def test_load_model_errors_cleanly_when_llama_server_missing(
        self, tmp_path, monkeypatch
    ):
        import asyncio

        monkeypatch.setattr("shutil.which", lambda cmd: None)
        mgr = LlamaRuntimeManager(
            runtimes_dir=tmp_path,
            platform="linux",
            which_fn=lambda cmd: None,
        )
        proxy = LlamaModelProxy(runtime_manager=mgr)

        with pytest.raises(RuntimeError, match="llama-server"):
            asyncio.run(proxy.load_model("gemma4_e4b_gguf"))


class TestLocalInferenceSupervisor:
    def test_pick_port_falls_back_when_preferred_is_busy(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            busy_port = s.getsockname()[1]
            chosen = _pick_local_port("127.0.0.1", busy_port)
            assert chosen != busy_port
            assert chosen > 0

    def test_build_command_dev_vs_frozen(self, monkeypatch):
        sup = LocalInferenceSupervisor(host="127.0.0.1", preferred_port=8008)
        monkeypatch.delattr("sys.frozen", raising=False)
        dev_cmd = sup._build_command(8123)
        assert dev_cmd[1:] == [
            "-m",
            "assistant.inference.server",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
        ]

        monkeypatch.setattr("sys.frozen", True, raising=False)
        frozen_cmd = sup._build_command(8123)
        assert frozen_cmd[1:] == [
            "--inference-server",
            "--inference-host",
            "127.0.0.1",
            "--inference-port",
            "8123",
        ]


class TestInferenceServerEndpoints:
    def test_status_and_runtime_endpoints_without_pytorch(self, tmp_path, monkeypatch):
        from assistant.inference import server as srv

        monkeypatch.setattr(srv, "_pytorch_available", lambda: False)
        monkeypatch.setattr("shutil.which", lambda cmd: None)
        # Keep model registry & runtime manager isolated to tmp_path
        monkeypatch.setenv("VII_RUNTIMES_DIR", str(tmp_path / "runtimes"))
        monkeypatch.setenv("VII_MODELS_DIR", str(tmp_path / "models"))

        with TestClient(srv.app) as client:
            r = client.get("/status")
            assert r.status_code == 200
            data = r.json()
            assert data["capabilities"]["pytorch"] is False
            assert data["capabilities"]["llama_cpp"] is True
            assert "llama-server" in data["runtimes"]

            rt = client.get("/runtimes/llama-server")
            assert rt.status_code == 200
            assert rt.json()["runtime"]["name"] == "llama-server"

            not_found = client.get("/runtimes/nonexistent")
            assert not_found.status_code == 404

            # Selecting a llama_cpp model when llama-server is absent returns 409
            r_missing_rt = client.post("/model", json={"model_key": "gemma4_e4b_gguf"})
            assert r_missing_rt.status_code == 409

            # Selecting a PyTorch-only model when PyTorch is absent returns 400
            r_no_torch = client.post("/model", json={"model_key": "qwen3_vl_4b"})
            assert r_no_torch.status_code == 400
            assert "PyTorch" in r_no_torch.json()["error_message"]


class TestHuggingFaceFallbackHelper:
    def test_resolve_url_and_headers_without_hf_hub(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def _block_hf(name, *args, **kwargs):
            if name == "huggingface_hub" or name.startswith("huggingface_hub."):
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_hf)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        monkeypatch.delenv("HF_ENDPOINT", raising=False)

        url, headers = _hf_resolve_url_and_headers("org/repo", "sub/file.onnx")
        assert url == "https://huggingface.co/org/repo/resolve/main/sub/file.onnx"
        assert "Authorization" not in headers

        monkeypatch.setenv("HF_TOKEN", "hf_secret_123")
        monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/")
        url2, headers2 = _hf_resolve_url_and_headers("org/repo", "model.bin")
        assert url2 == "https://mirror.example/org/repo/resolve/main/model.bin"
        assert headers2["Authorization"] == "Bearer hf_secret_123"


class TestAvailableModelsFiltering:
    def test_filters_pytorch_models_when_server_lacks_pytorch(self, monkeypatch):
        from assistant.app import view_model as vm_mod

        fake_vii = SimpleNamespace(
            inference_client=SimpleNamespace(pytorch_available=False)
        )
        monkeypatch.setattr(vm_mod, "vii", fake_vii)
        vm = vm_mod.AppViewModel()

        models_no_torch = vm.getAvailableModels()
        keys_no_torch = {m["key"] for m in models_no_torch}
        assert "none" in keys_no_torch
        assert "gemma4_e4b_gguf" in keys_no_torch
        assert "qwen3_vl_4b" not in keys_no_torch

        fake_vii.inference_client.pytorch_available = True
        keys_with_torch = {m["key"] for m in vm.getAvailableModels()}
        assert "qwen3_vl_4b" in keys_with_torch
        assert "gemma4_e4b_gguf" in keys_with_torch


class TestConfigDirOverride:
    def test_resolve_config_dir_honors_env_override(self, tmp_path, monkeypatch):
        from assistant.services.config_file_adapter import resolve_config_dir

        monkeypatch.delenv("VII_CONFIG_DIR", raising=False)
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        assert resolve_config_dir() == Path.home() / ".config" / "vii"

        monkeypatch.setenv("VII_CONFIG_DIR", "   ")
        assert resolve_config_dir() == Path.home() / ".config" / "vii"

        custom = tmp_path / "isolated-cfg"
        monkeypatch.setenv("VII_CONFIG_DIR", str(custom))
        assert resolve_config_dir() == custom


class TestInferenceServerModeSwitching:
    def test_normalize_mode_and_legacy_fallback(self):
        from assistant.model.app_config import normalize_inference_server_mode

        assert (
            normalize_inference_server_mode("local", fallback_url="http://desk:8008")
            == "local"
        )
        assert normalize_inference_server_mode("remote", fallback_url="") == "remote"
        assert normalize_inference_server_mode("REMOTE", fallback_url="") == "remote"
        # Legacy config without inference_server_mode infers from URL
        assert (
            normalize_inference_server_mode(None, fallback_url="http://desk:8008")
            == "remote"
        )
        assert (
            normalize_inference_server_mode("", fallback_url="http://desk:8008")
            == "remote"
        )
        assert normalize_inference_server_mode(None, fallback_url="") == "local"
        # Unimplemented mode falls back cleanly
        assert normalize_inference_server_mode("auto", fallback_url="") == "local"

    def test_switching_local_and_remote_preserves_remote_url(self, monkeypatch):
        from sivkit.storage.in_memory_store import InMemoryStore

        from assistant.facade import Facade
        from assistant.inference_client import InferenceServerClient
        from assistant.model.app_config import ViiConfig

        class _FakeSupervisor:
            def __init__(self) -> None:
                self.started = 0
                self.stopped = 0

            def ensure_started(self) -> str:
                self.started += 1
                return "http://127.0.0.1:8123"

            def stop(self) -> None:
                self.stopped += 1

        f = object.__new__(Facade)
        f._app = None
        f._config_store = InMemoryStore()
        f._config_store.insert_one(
            ViiConfig(
                inference_server_mode="remote",
                inference_server_url="http://desk:8008",
            )
        )
        sup = _FakeSupervisor()
        f._local_inference = sup
        f._last_inference_target = None
        f.inference_client = InferenceServerClient(base_url="http://desk:8008")

        # 1. Remote mode uses saved URL and stops local supervisor
        assert f.sync_inference_server() == "http://desk:8008"
        assert f.inference_client.base_url == "http://desk:8008"
        assert sup.stopped == 1
        assert sup.started == 0

        # 2. Switching to local starts managed local process while keeping saved URL
        cfg = f.get_config()
        cfg.inference_server_mode = "local"
        f.update_config(cfg)
        assert f.sync_inference_server() == "http://127.0.0.1:8123"
        assert f.inference_client.base_url == "http://127.0.0.1:8123"
        assert f.get_config().inference_server_url == "http://desk:8008"
        assert sup.started == 1

        # 3. Switching back to remote immediately reuses the preserved URL
        cfg = f.get_config()
        cfg.inference_server_mode = "remote"
        f.update_config(cfg)
        assert f.sync_inference_server() == "http://desk:8008"
        assert f.inference_client.base_url == "http://desk:8008"
        assert sup.stopped == 2

    def test_acp_resolve_inference_url_respects_local_mode(self, tmp_path, monkeypatch):
        import json

        from assistant.acp import agent as acp_agent

        cfg_path = tmp_path / "config.json"
        monkeypatch.setattr(acp_agent, "DEFAULT_VII_CONFIG_PATH", cfg_path)
        monkeypatch.delenv("VII_INFERENCE_URL", raising=False)

        cfg_path.write_text(
            json.dumps(
                {
                    "inference_server_mode": "local",
                    "inference_server_url": "http://desk:8008",
                }
            ),
            encoding="utf-8",
        )
        assert acp_agent.resolve_inference_url() == acp_agent.DEFAULT_INFERENCE_URL

        cfg_path.write_text(
            json.dumps(
                {
                    "inference_server_mode": "remote",
                    "inference_server_url": "http://desk:8008/",
                }
            ),
            encoding="utf-8",
        )
        assert acp_agent.resolve_inference_url() == "http://desk:8008"

        # Legacy config with no mode field still honors non-empty URL
        cfg_path.write_text(
            json.dumps({"inference_server_url": "http://desk:8008"}),
            encoding="utf-8",
        )
        assert acp_agent.resolve_inference_url() == "http://desk:8008"
