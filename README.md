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

Build the installer (add `-Fast` for quick `zip/1` compression during local iteration):
```powershell
powershell -ExecutionPolicy Bypass -File "scripts\build_windows.ps1" -Fast
```
Then run the generated setup wizard (includes Start Menu shortcut, optional autostart, and Add/Remove Programs uninstaller):
```powershell
& "$env:LOCALAPPDATA\vii-assistant-build\installer\vii-assistant-setup-0.1.0.exe"
```
*(Drop `-Fast` for smaller LZMA2 release builds; pass `-SkipInstaller` to build only the portable `.exe` folder.)*

# Credits
Thank you to the developers of the (Handy)[https://github.com/cjpais/Handy] app which heavily inspired the transcription feature in vii.
