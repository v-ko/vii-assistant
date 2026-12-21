"""Thin PyInstaller entry point so `assistant` and `sivkit` stay unpacked in `_internal/`.

Keeping first-party packages unpacked under `_internal/` instead of inside the PYZ
archive lets local/dev updates patch code, QML, web assets, and `_build_info.json`
in-place in a few seconds while keeping the installed `vii-assistant.exe` identical
to production.
"""

from assistant.main import main

if __name__ == "__main__":
    main()
