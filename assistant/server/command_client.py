import http.client  # shaves 100ms off command-issue app runs compared to requests
import os
import tempfile
from pathlib import Path

DESKTOP_TOKEN_FILE = Path.home() / ".config" / "vii-assistant" / "desktop-token"

_SIMPLE_POST_COMMANDS = {
    "toggle_terminal",
    "confirm",
    "stop",
    "toggle_recording",
    "snippet",
}


def write_desktop_token(token: str, token_file: Path = DESKTOP_TOKEN_FILE) -> None:
    """Persist the running desktop server's bearer token with owner-only permissions."""
    token_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(token_file.parent, 0o700)
    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=token_file.parent, prefix=".desktop-token.", suffix=".tmp"
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(token)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.replace(tmp_path, token_file)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def remove_desktop_token(
    expected_token: str, token_file: Path = DESKTOP_TOKEN_FILE
) -> None:
    """Remove the persisted desktop token if it still belongs to this process."""
    try:
        if token_file.read_text(encoding="utf-8").strip() == expected_token:
            token_file.unlink(missing_ok=True)
    except OSError:
        pass


def read_desktop_token(token_file: Path = DESKTOP_TOKEN_FILE) -> str:
    try:
        return token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def port_is_taken(port: int) -> bool:
    try:
        conn = http.client.HTTPConnection("localhost", port, timeout=0.5)
        conn.request("GET", "/health")
        conn.getresponse()
        conn.close()
        return True
    except (ConnectionRefusedError, OSError, http.client.HTTPException):
        return False


def send_command(
    port: int, command_name: str, token_file: Path = DESKTOP_TOKEN_FILE
) -> bool:
    try:
        if command_name in _SIMPLE_POST_COMMANDS:
            token = read_desktop_token(token_file)
            if not token:
                print(f"Could not read desktop server token from {token_file}")
                return False
            conn = http.client.HTTPConnection("localhost", port, timeout=2)
            conn.request(
                "POST",
                f"/{command_name}",
                headers={"Authorization": f"Bearer {token}"},
            )
            response = conn.getresponse()
            conn.close()
            return response.status == 200
        else:
            print(f"Unknown command: {command_name}")
            return False
    except (ConnectionRefusedError, OSError, http.client.HTTPException):
        print(f"Could not connect to server at localhost:{port}")
        return False
