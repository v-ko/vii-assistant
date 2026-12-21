# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for packaging the vii-assistant Windows frontend.

Build on Windows (after `npm run build:vii` to generate `assistant/web/_web_app_dist`):
    pyinstaller deploy/vii-assistant.spec
"""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

REPO_ROOT = Path(SPECPATH).resolve().parent

# Locate sivkit source so PyInstaller can also find its PEP 420 namespace subpackages
# (sivkit.storage, sivkit.libs, sivkit.platform, etc. lack __init__.py).
_sivkit_candidates = []
if os.environ.get("VII_SIVKIT_SRC"):
    _sivkit_candidates.append(Path(os.environ["VII_SIVKIT_SRC"]))
_sivkit_candidates.append(REPO_ROOT.parent / "sivkit" / "python")

SIVKIT_SRC = next((p for p in _sivkit_candidates if (p / "sivkit").is_dir()), None)


def _discover_package_modules(pkg_parent: Path, pkg_name: str) -> list[str]:
    """Recursively discover all Python modules under pkg_parent/pkg_name,
    including PEP 420 namespace subpackages without __init__.py."""
    pkg_dir = pkg_parent / pkg_name
    if not pkg_dir.is_dir():
        return []
    modules = [pkg_name]
    for py_file in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(pkg_parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            modules.append(".".join(parts))
    return sorted(set(modules))


def _collect_tree_datas(src_dir: Path, dst_root: str) -> list[tuple[str, str]]:
    """Collect a directory tree as PyInstaller datas, excluding __pycache__ and bytecode."""
    if not src_dir.is_dir():
        return []
    entries: list[tuple[str, str]] = []
    for file_path in sorted(src_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(src_dir)
        if "__pycache__" in rel.parts or file_path.suffix in {".pyc", ".pyo"}:
            continue
        dst_dir = str(Path(dst_root) / rel.parent).replace("\\", "/")
        if dst_dir.endswith("/."):
            dst_dir = dst_dir[:-2]
        entries.append((str(file_path), dst_dir))
    return entries


sivkit_hiddenimports = (
    _discover_package_modules(SIVKIT_SRC, "sivkit")
    if SIVKIT_SRC is not None
    else collect_submodules("sivkit")
)
pathex = [str(REPO_ROOT)]
if SIVKIT_SRC is not None:
    pathex.append(str(SIVKIT_SRC))

web_dist = REPO_ROOT / "assistant" / "web" / "_web_app_dist"
if not web_dist.is_dir():
    print(
        f"WARNING: {web_dist} not found — run `npm run build:vii` to bundle web pages."
    )

# Bundle first-party source trees (`assistant`, `agents`, `sivkit`) unpacked under
# `_internal/` so fast in-place patching can update them via robocopy without re-running
# PyInstaller whenever third-party dependencies have not changed.
datas = _collect_tree_datas(REPO_ROOT / "assistant", "assistant")
datas += _collect_tree_datas(REPO_ROOT / "agents", "agents")
if SIVKIT_SRC is not None:
    datas += _collect_tree_datas(SIVKIT_SRC / "sivkit", "sivkit")

icon_path = REPO_ROOT / "deploy" / "vii-assistant.ico"

# Exclude heavy PyTorch/HF inference packages and unused Qt/stdlib modules to keep the
# bundle lean while preserving local ONNX ASR + llama-server inference support.
excludes = [
    "torch",
    "torchvision",
    "transformers",
    "onnxruntime_gpu",
    "sentencepiece",
    "safetensors",
    "huggingface_hub",
    "pytest",
    "tkinter",
    "unittest",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDBus",
    "PySide6.QtDesigner",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHelp",
    "PySide6.QtLocation",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNfc",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtQuick3D",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtXml",
]

onnxruntime_binaries = collect_dynamic_libs("onnxruntime")

a = Analysis(
    [str(REPO_ROOT / "deploy" / "pyinstaller_entry.py")],
    pathex=pathex,
    binaries=onnxruntime_binaries,
    datas=datas,
    hiddenimports=sivkit_hiddenimports
    + collect_submodules("uvicorn")
    + collect_submodules("onnxruntime")
    + [
        "assistant.main",
        "assistant.inference.server",
        "assistant.inference.runtime_manager",
        "assistant.inference.llama_model_proxy",
        "assistant.inference.transcription",
        "assistant.inference.transcription_service",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtMultimedia",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickControls2",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# Remove first-party packages from PYZ so Python's PathFinder always loads the unpacked
# `_internal/assistant` and `_internal/sivkit` trees instead of shadowed PYZ bytecode.
def _is_first_party_module(mod_name: str) -> bool:
    return (
        mod_name == "assistant"
        or mod_name.startswith("assistant.")
        or mod_name == "sivkit"
        or mod_name.startswith("sivkit.")
    )


a.pure[:] = [item for item in a.pure if not _is_first_party_module(item[0])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="vii-assistant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(icon_path) if icon_path.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="vii-assistant",
)
