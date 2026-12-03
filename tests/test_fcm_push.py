"""Workflow test for desktop FCM HTTP v1 push delivery and token lifecycle."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from assistant.services.fcm_push import FCM_SCOPE, FcmPushError, FcmPushService


def _generate_rsa_pem() -> str:
    proc = subprocess.run(
        ["openssl", "genrsa", "2048"],
        capture_output=True,
        check=True,
    )
    return proc.stdout.decode("ascii")


def _decode_jwt_part(part: str) -> dict:
    padded = part + "=" * (-len(part) % 4)
    return json.loads(base64.urlsafe_b64decode(padded))


def test_fcm_push_workflow(tmp_path: Path) -> None:
    sa_path = tmp_path / "fcm-service-account.json"
    sa_path.write_text(
        json.dumps(
            {
                "type": "service_account",
                "project_id": "vii-test-proj",
                "client_email": "fcm@vii-test-proj.iam.gserviceaccount.com",
                "private_key": _generate_rsa_pem(),
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        ),
        encoding="utf-8",
    )

    phone_cfg: dict = {"fcm_service_account": str(sa_path), "fcm_token": None}
    oauth_calls: list[dict] = []
    fcm_calls: list[dict] = []
    fail_unregistered = False

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://oauth2.googleapis.com/token":
            form = parse_qs(request.content.decode("utf-8"))
            assertion = form["assertion"][0]
            header_b64, claims_b64, sig_b64 = assertion.split(".")
            assert sig_b64
            oauth_calls.append(
                {
                    "header": _decode_jwt_part(header_b64),
                    "claims": _decode_jwt_part(claims_b64),
                }
            )
            return httpx.Response(
                200, json={"access_token": "ya29.test-access-token", "expires_in": 3600}
            )

        if (
            str(request.url)
            == "https://fcm.googleapis.com/v1/projects/vii-test-proj/messages:send"
        ):
            assert request.headers["Authorization"] == "Bearer ya29.test-access-token"
            fcm_calls.append(json.loads(request.content.decode("utf-8")))
            if fail_unregistered:
                return httpx.Response(
                    404,
                    json={
                        "error": {
                            "code": 404,
                            "status": "NOT_FOUND",
                            "details": [{"errorCode": "UNREGISTERED"}],
                        }
                    },
                )
            return httpx.Response(
                200, json={"name": "projects/vii-test-proj/messages/m-1"}
            )

        raise AssertionError(f"Unexpected URL: {request.url}")

    transport = httpx.MockTransport(handler)
    service = FcmPushService(
        get_phone_config=lambda: phone_cfg,
        on_token_unregistered=lambda: phone_cfg.__setitem__("fcm_token", None),
        client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    async def scenario() -> None:
        nonlocal fail_unregistered

        # Step 1: Without a phone token, status is unconfigured and sending fails cleanly.
        status = service.get_status()
        assert status["configured"] is False
        assert status["has_service_account"] is True
        assert status["has_token"] is False
        with pytest.raises(FcmPushError) as missing_err:
            await service.send_push(push_type="call", title="Vii")
        assert missing_err.value.status_code == 400

        # Step 2: Register a phone token and send an incoming call push; verify JWT + data-only payload.
        phone_cfg["fcm_token"] = "fcm-device-token-123"
        assert service.get_status()["configured"] is True

        call_res = await service.send_push(
            push_type="call",
            title="Vii",
            body="Agent needs approval",
            session_id="sess-42",
        )
        assert call_res["message_name"] == "projects/vii-test-proj/messages/m-1"
        assert call_res["call_id"]
        assert len(oauth_calls) == 1
        assert oauth_calls[0]["header"]["alg"] == "RS256"
        assert oauth_calls[0]["claims"]["scope"] == FCM_SCOPE

        msg = fcm_calls[0]["message"]
        assert msg["token"] == "fcm-device-token-123"
        assert msg["android"]["priority"] == "HIGH"
        assert (
            "notification" not in msg
        )  # must stay data-only so Android calls onMessageReceived
        assert msg["data"] == {
            "type": "call",
            "title": "Vii",
            "body": "Agent needs approval",
            "sessionId": "sess-42",
            "callId": call_res["call_id"],
        }

        # Step 3: Second push reuses the cached OAuth2 access token instead of re-signing.
        await service.send_push(push_type="alert", title="Vii", body="Done")
        assert len(oauth_calls) == 1
        assert len(fcm_calls) == 2

        # Step 4: An UNREGISTERED response from FCM clears the stale stored device token.
        fail_unregistered = True
        with pytest.raises(FcmPushError) as stale_err:
            await service.send_push(push_type="alert", title="Vii")
        assert stale_err.value.unregistered is True
        assert stale_err.value.status_code == 410
        assert phone_cfg["fcm_token"] is None

    asyncio.run(scenario())
