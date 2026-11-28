"""Write-authority guard for the shared context store.

The context store is written by two processes that share one synced copy:

- ``"vii-assistant"`` — the desktop client / GUI.
- ``"inference-server"`` — the model server (possibly on another host).

Most fields are owned by exactly one side. This guard is a *development-time
assertion*: it fires on every local write and raises ``ValueError`` when a side
touches a field it does not own, so the offending code path fails loud instead
of silently producing a split-brain state.

It is wired as the FIRST on-changes callback on each store, skipping only the
known peer sync token::

    def _guard(delta: Delta, origin: Origin | None) -> None:
        if origin is sync.origin:
            return
        authority_guard("inference-server", delta)

Note: skipping the peer token preserves the current development-time local guard;
inbound validation at the receive boundary is a separate review track.
"""

from __future__ import annotations

from sivkit.storage.delta import Delta


def authority_guard(role: str, delta: Delta) -> None:
    """Raise ValueError if ``role`` writes a field it does not own."""
    for change in delta.changes():
        if change.is_create():
            # Items are created with their full state by whichever side births
            # them; ownership only constrains subsequent updates.
            continue
        fields = change.forward_component or {}
        request = fields.get("request")
        req = request if isinstance(request, dict) else {}
        if role == "inference-server":
            if "cancelled" in fields:
                raise ValueError("inference-server may not write 'cancelled'")
            tf = fields.get("teacher_feedback")
            if tf is not None and tf != "pending":
                raise ValueError("inference-server may not write a verdict")
        elif role == "vii-assistant":
            if "result" in req or "completed" in req:
                raise ValueError("vii-assistant may not write request.result/completed")
