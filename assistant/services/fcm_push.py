"""Send high-priority data-only FCM HTTP v1 pushes to the paired phone app."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

try:
    from cryptography.hazmat.primitives import (
        hashes as _crypto_hashes,
        serialization as _crypto_serialization,
    )
    from cryptography.hazmat.primitives.asymmetric import padding as _crypto_padding
except ImportError:
    _crypto_hashes = None  # type: ignore[assignment]
    _crypto_serialization = None  # type: ignore[assignment]
    _crypto_padding = None  # type: ignore[assignment]

from assistant.services.config_file_adapter import CONFIG_DIR

log = logging.getLogger(__name__)

FCM_SCOPE = "https://www.googleapis.com/auth/firebase.messaging"
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
DEFAULT_SERVICE_ACCOUNT_PATH = CONFIG_DIR / "fcm-service-account.json"
VALID_PUSH_TYPES = ("alert", "call", "cancel_call")


class FcmPushError(RuntimeError):
    """Raised when an FCM push cannot be configured or delivered."""

    def __init__(
        self, message: str, *, status_code: int = 502, unregistered: bool = False
    ):
        super().__init__(message)
        self.status_code = status_code
        self.unregistered = unregistered


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_rs256_sync(signing_input: bytes, private_key_pem: str) -> bytes:
    """Sign bytes with RS256 using cryptography if installed, else openssl."""
    if (
        _crypto_serialization is not None
        and _crypto_padding is not None
        and _crypto_hashes is not None
    ):
        key = _crypto_serialization.load_pem_private_key(
            private_key_pem.encode("utf-8"), password=None
        )
        return key.sign(  # type: ignore[union-attr]
            signing_input, _crypto_padding.PKCS1v15(), _crypto_hashes.SHA256()
        )

    key_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", prefix="vii-fcm-", suffix=".pem", delete=False
        ) as tmp:
            os.chmod(tmp.name, 0o600)
            tmp.write(private_key_pem)
            key_path = tmp.name
        run_kwargs: dict[str, Any] = {
            "input": signing_input,
            "capture_output": True,
            "check": False,
        }
        if sys.platform == "win32":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["openssl", "dgst", "-sha256", "-sign", key_path],
            **run_kwargs,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise FcmPushError(
                f"Failed to sign FCM JWT with openssl: {err}", status_code=500
            )
        return proc.stdout
    finally:
        if key_path:
            try:
                os.unlink(key_path)
            except OSError:
                pass


def _build_service_account_jwt(
    service_account: dict[str, Any], now: float | None = None
) -> str:
    issued_at = int(now if now is not None else time.time())
    token_uri = str(service_account.get("token_uri") or DEFAULT_TOKEN_URI)
    header = _b64url(
        json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    claims = _b64url(
        json.dumps(
            {
                "iss": service_account["client_email"],
                "scope": FCM_SCOPE,
                "aud": token_uri,
                "iat": issued_at,
                "exp": issued_at + 3600,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{claims}".encode("ascii")
    signature = _sign_rs256_sync(signing_input, str(service_account["private_key"]))
    return f"{header}.{claims}.{_b64url(signature)}"


def _is_unregistered_error(response: httpx.Response) -> bool:
    try:
        body = response.json()
    except ValueError:
        return False
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return False
    if err.get("status") == "NOT_FOUND":
        return True
    for detail in err.get("details") or []:
        if isinstance(detail, dict) and detail.get("errorCode") == "UNREGISTERED":
            return True
    return False


class FcmPushService:
    """Stateless-friendly FCM HTTP v1 sender with short-lived OAuth2 token caching."""

    def __init__(
        self,
        get_phone_config: Callable[[], dict[str, Any]],
        on_token_unregistered: Callable[[], None] | None = None,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._get_phone_config = get_phone_config
        self._on_token_unregistered = on_token_unregistered
        self._client_factory = client_factory or (
            lambda: httpx.AsyncClient(timeout=15.0)
        )
        self._cached_sa_path: str | None = None
        self._cached_access_token: str | None = None
        self._cached_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    def resolve_service_account_path(self) -> Path | None:
        phone_cfg = self._get_phone_config() or {}
        configured = str(phone_cfg.get("fcm_service_account") or "").strip()
        if configured:
            return Path(configured).expanduser()
        env_path = os.environ.get("VII_FCM_SERVICE_ACCOUNT", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        if DEFAULT_SERVICE_ACCOUNT_PATH.exists():
            return DEFAULT_SERVICE_ACCOUNT_PATH
        return None

    def get_status(self) -> dict[str, Any]:
        phone_cfg = self._get_phone_config() or {}
        token = str(phone_cfg.get("fcm_token") or "").strip()
        sa_path = self.resolve_service_account_path()
        has_sa = bool(sa_path and sa_path.is_file())
        has_token = bool(token)

        if not has_sa:
            reason = (
                f"Service account JSON not found at {sa_path}"
                if sa_path
                else f"No Firebase service account configured (set path or place at {DEFAULT_SERVICE_ACCOUNT_PATH})"
            )
        elif not has_token:
            reason = "Phone has not registered an FCM push token yet"
        else:
            reason = "ready"

        return {
            "configured": has_sa and has_token,
            "reason": reason,
            "has_token": has_token,
            "has_service_account": has_sa,
            "service_account_path": str(sa_path) if sa_path else "",
        }

    def _load_service_account(self) -> tuple[Path, dict[str, Any]]:
        sa_path = self.resolve_service_account_path()
        if not sa_path or not sa_path.is_file():
            raise FcmPushError(
                f"Firebase service account JSON not found (expected {sa_path or DEFAULT_SERVICE_ACCOUNT_PATH})",
                status_code=400,
            )
        try:
            data = json.loads(sa_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FcmPushError(
                f"Could not read service account JSON: {exc}", status_code=400
            ) from exc

        for field in ("project_id", "client_email", "private_key"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                raise FcmPushError(
                    f"Service account JSON is missing required field {field!r}",
                    status_code=400,
                )
        return sa_path, data

    async def _get_access_token(
        self, client: httpx.AsyncClient, sa_path: Path, service_account: dict[str, Any]
    ) -> str:
        sa_key = str(sa_path)
        now = time.time()
        if (
            self._cached_access_token
            and self._cached_sa_path == sa_key
            and now < self._cached_expires_at - 60
        ):
            return self._cached_access_token

        async with self._token_lock:
            now = time.time()
            if (
                self._cached_access_token
                and self._cached_sa_path == sa_key
                and now < self._cached_expires_at - 60
            ):
                return self._cached_access_token

            assertion = await asyncio.to_thread(
                _build_service_account_jwt, service_account, now
            )
            token_uri = str(service_account.get("token_uri") or DEFAULT_TOKEN_URI)
            resp = await client.post(
                token_uri,
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                    "assertion": assertion,
                },
            )
            if resp.status_code >= 400:
                raise FcmPushError(
                    f"Google OAuth token exchange failed ({resp.status_code}): {resp.text[:300]}",
                    status_code=502,
                )
            token_data = resp.json()
            access_token = token_data.get("access_token")
            if not isinstance(access_token, str) or not access_token:
                raise FcmPushError(
                    "Google OAuth response missing access_token", status_code=502
                )
            expires_in = int(token_data.get("expires_in", 3600))
            self._cached_sa_path = sa_key
            self._cached_access_token = access_token
            self._cached_expires_at = time.time() + expires_in
            return access_token

    async def send_push(
        self,
        *,
        push_type: str = "alert",
        title: str = "Vii",
        body: str = "",
        session_id: str = "",
        call_id: str = "",
        reply_id: str = "",
        token: str | None = None,
    ) -> dict[str, Any]:
        if push_type not in VALID_PUSH_TYPES:
            raise FcmPushError(
                f"Invalid push type {push_type!r}; expected one of {', '.join(VALID_PUSH_TYPES)}",
                status_code=400,
            )

        sa_path, service_account = self._load_service_account()
        phone_cfg = self._get_phone_config() or {}
        target_token = (
            token if token is not None else str(phone_cfg.get("fcm_token") or "")
        ).strip()
        if not target_token:
            raise FcmPushError(
                "No FCM device token registered for the paired phone",
                status_code=400,
            )

        resolved_call_id = call_id or (
            uuid.uuid4().hex[:12] if push_type == "call" else ""
        )
        ttl = "60s" if push_type in ("call", "cancel_call") else "300s"

        # Data-only message ensures Android always invokes ViiMessagingService.onMessageReceived
        # even when the app is killed, allowing full-screen CallStyle ringing notifications.
        data: dict[str, str] = {
            "type": push_type,
            "title": title or "Vii",
            "body": body,
            "sessionId": session_id,
            "callId": resolved_call_id,
        }
        if reply_id:
            data["replyId"] = reply_id
        payload = {
            "message": {
                "token": target_token,
                "android": {
                    "priority": "HIGH",
                    "ttl": ttl,
                },
                "data": data,
            }
        }

        project_id = service_account["project_id"]
        url = f"https://fcm.googleapis.com/v1/projects/{project_id}/messages:send"

        async with self._client_factory() as client:
            access_token = await self._get_access_token(
                client, sa_path, service_account
            )
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {access_token}"},
                json=payload,
            )

        if resp.status_code >= 400:
            unregistered = _is_unregistered_error(resp)
            if unregistered and token is None and self._on_token_unregistered:
                log.warning(
                    "FCM token is unregistered; clearing stored phone push token"
                )
                self._on_token_unregistered()
            raise FcmPushError(
                f"FCM send failed ({resp.status_code}): {resp.text[:300]}",
                status_code=410 if unregistered else 502,
                unregistered=unregistered,
            )

        res_json = resp.json()
        return {
            "message_name": res_json.get("name", ""),
            "type": push_type,
            "call_id": resolved_call_id,
        }
