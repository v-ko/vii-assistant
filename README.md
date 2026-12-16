# Vii-assistant
A prototype for an assistant that does computer-use tasks, using screen capture and synthetic user actions.

Mainly the app now has a transcription (STT) service that's useful - you can toggle voice recording with a shortcut, and have the transcribed text be pasted (via ydotool) at the current cursor position. Transcription is done continuously, so the wait time is max 10-15 secs.

# Install instructions
You run the inference server (`vii-inference`) and desktop app (`vii-assistant`) separately (they can be on different machines, or WSL + Windows).

## Inference server in WSL (with systemd)
Requires Python 3.13+ and `systemd=true` in `/etc/wsl.conf`:
```bash
uv venv ../dev_venv --python 3.13
uv pip install --python ../dev_venv/bin/python -e ../sivkit/python -e ".[inference]"

mkdir -p ~/.local/bin ~/.config/vii-assistant ~/.config/systemd/user
ln -sfn "$(realpath ../dev_venv/bin/vii-inference)" ~/.local/bin/vii-inference
printf "VII_INFERENCE_HOST=0.0.0.0\nVII_INFERENCE_PORT=8008\n" > ~/.config/vii-assistant/inference.env
ln -sfn "$(realpath deploy/vii-inference.service)" ~/.config/systemd/user/vii-inference.service

systemctl --user daemon-reload
systemctl --user enable --now vii-inference.service
```

## Windows desktop app & installer
One-time prereqs on Windows PowerShell: `winget install astral-sh.uv JRSoftware.InnoSetup`

Build and silently install the packaged Windows app (also installs `vii-run-dev` on both WSL & Windows `PATH`):
```bash
# From WSL (fast zip/1 build + silent upgrade + launch):
scripts/install_windows.sh

# Or only bootstrap the lightweight Windows dev venv + `vii-run-dev` (seconds, no installer):
scripts/install_windows.sh --dev-only
```
Or directly from Windows PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File "scripts\install_windows.ps1"
```
*(Pass `--release` / `-Release` for smaller LZMA2 builds, `--no-launch` / `-NoLaunch` to skip auto-launch, or `--interactive` / `-Interactive` to run the GUI wizard.)*

## Fast dev launch (`vii-run-dev`) & WSL-first testing
Edit and run unit tests in WSL (`/home/p10/projects/misli/vii-assistant`), and start a live Windows GUI instance in ~1 second (no PyInstaller/Inno Setup wait) via `vii-run-dev` from **either WSL or Windows**:
```bash
vii-run-dev                     # Stop any running instance and launch from live WSL source
vii-run-dev --bg                # Launch detached in the background (Windows: vii-run-dev -Background)
vii-run-dev --isolated-config   # Use a temporary VII_CONFIG_DIR (leaves config.json untouched)

# Run ad-hoc Windows Python scripts/tests directly from WSL
scripts/win_python.sh --isolated-config -c "import assistant.services.config_file_adapter as c; print(c.CONFIG_DIR)"
```
`--isolated-config` sets `VII_CONFIG_DIR` to a temporary directory on Windows NTFS so tests never touch `%USERPROFILE%\.config\vii-assistant\config.json`. For direct WSL→Windows `127.0.0.1` loopback, set `networkingMode=mirrored` under `[wsl2]` in `%USERPROFILE%\.wslconfig` (active after `wsl --shutdown`).

# Credits
Thank you to the developers of the (Handy)[https://github.com/cjpais/Handy] app which heavily inspired the transcription feature in vii.
