import hmac
from typing import Any

import sivkit
from fastapi import APIRouter, Depends, Header, HTTPException, WebSocket
from pydantic import BaseModel

import assistant.actions.app as app_actions
import assistant.actions.phone as phone_actions
import assistant.actions.terminal as terminal_actions
import assistant.procedures.recording as recording
import assistant.procedures.snippet as snippet
from assistant.facade import vii
from assistant.web.page_token import PAGE_TOKEN

# Create the FastAPI app
router = APIRouter()


class CommandResponse(BaseModel):
    """Model for command responses."""

    success: bool
    message: str


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok", "service": "screenshot-assistant", "version": "0.1.0"}


@router.post("/toggle_terminal", response_model=CommandResponse)
def toggle_terminal() -> CommandResponse:
    """Toggle the terminal window."""

    sivkit.call_delayed(terminal_actions.toggle_terminal, 0)
    return CommandResponse(success=True, message="Terminal toggled")


@router.post("/stop", response_model=CommandResponse)
def stop_assistant() -> CommandResponse:
    """Interrupt assistant execution."""
    sivkit.call_delayed(app_actions.stop_assistant, 0)
    return CommandResponse(success=True, message="Assistant stopped")


@router.post("/toggle_recording", response_model=CommandResponse)
def toggle_recording() -> CommandResponse:
    """Toggle audio recording for transcription."""
    sivkit.call_delayed(recording.toggle_recording, 0)
    return CommandResponse(success=True, message="Recording toggled")


@router.post("/snippet", response_model=CommandResponse)
def take_snippet() -> CommandResponse:
    """Activate screen snippet overlay for region selection."""
    sivkit.call_delayed(snippet.start_snippet, 0)
    return CommandResponse(success=True, message="Snippet overlay activated")


# ── Supervised mode routes ───────────────────────────────────────


@router.post("/supervised/correct", response_model=CommandResponse)
def supervised_correct() -> CommandResponse:
    """Supervisor marks current turn as correct."""
    gate = vii.project_manager.hybrid_segment_service.supervised_gate
    sivkit.call_delayed(gate.submit_correct, 0)
    return CommandResponse(success=True, message="Marked correct")


@router.post("/supervised/pass", response_model=CommandResponse)
def supervised_pass() -> CommandResponse:
    """Supervisor passes (no label)."""
    gate = vii.project_manager.hybrid_segment_service.supervised_gate
    sivkit.call_delayed(gate.submit_pass, 0)
    return CommandResponse(success=True, message="Marked pass")


class SupervisedErrorRequest(BaseModel):
    correction: str


@router.post("/supervised/error", response_model=CommandResponse)
def supervised_error(body: SupervisedErrorRequest) -> CommandResponse:
    """Supervisor marks turn as error with correction text."""
    gate = vii.project_manager.hybrid_segment_service.supervised_gate
    sivkit.call_delayed(gate.submit_error, 0, args=[body.correction])
    return CommandResponse(success=True, message="Marked error")


# ── Phone page routes ────────────────────────────────────────────────


def require_page_token(authorization: str = Header(default="")) -> None:
    if not hmac.compare_digest(authorization.encode(), f"Bearer {PAGE_TOKEN}".encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")


class PairingTextRequest(BaseModel):
    text: str


# The page's TrustedDevice from sivkit.
class PhoneDevice(BaseModel):
    publicKey: str
    name: str
    pairedAt: str
    lastSeen: str | None = None


@router.post("/phone/pairing_text", dependencies=[Depends(require_page_token)])
def phone_pairing_text(body: PairingTextRequest) -> CommandResponse:
    sivkit.call_delayed(phone_actions.set_pairing_text, 0, args=[body.text])
    return CommandResponse(success=True, message="Pairing text shown")


@router.post("/phone/pairing_expired", dependencies=[Depends(require_page_token)])
def phone_pairing_expired() -> CommandResponse:
    sivkit.call_delayed(phone_actions.end_pairing, 0)
    return CommandResponse(success=True, message="Pairing ended")


@router.post("/phone/device", dependencies=[Depends(require_page_token)])
def phone_device(body: PhoneDevice) -> CommandResponse:
    sivkit.call_delayed(
        phone_actions.save_phone_device, 0, args=[body.model_dump(exclude_none=True)]
    )
    return CommandResponse(success=True, message="Phone saved")


@router.post("/phone/password_changed", dependencies=[Depends(require_page_token)])
def phone_password_changed() -> CommandResponse:
    sivkit.call_delayed(phone_actions.password_changed, 0)
    return CommandResponse(success=True, message="Password saved")


WS_AUTH_SUBPROTOCOL = "vii-token"


@router.websocket("/ws/agent-sync")
async def agent_sync_ws(websocket: WebSocket) -> None:
    subprotocols = websocket.scope.get("subprotocols") or []
    token = (
        subprotocols[1]
        if len(subprotocols) >= 2 and subprotocols[0] == WS_AUTH_SUBPROTOCOL
        else ""
    )
    if not hmac.compare_digest(token.encode(), PAGE_TOKEN.encode()):
        await websocket.close(code=4401, reason="Unauthorized")
        return
    await vii.agent_sync_endpoint.serve(websocket, subprotocol=WS_AUTH_SUBPROTOCOL)
