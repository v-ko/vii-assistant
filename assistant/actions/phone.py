"""Actions for the phone call listener and its settings."""

from __future__ import annotations

import secrets

from sivkit.libs.action import action

from assistant.facade import vii


@action("phone.set_account")
def set_phone_account(service: str, account: str, password: str) -> None:
    cfg = vii.get_config()
    # A password from the user replaces a pending change.
    cfg.phone = {
        **cfg.phone,
        "service": service,
        "account": account,
        "password": password,
        "new_password": None,
    }
    vii.update_config(cfg)


@action("phone.set_listening")
def set_phone_listening(listening: bool) -> None:
    vs = vii.app.view_state.phone_VS
    if not listening:
        vs.pairing = False
        vs.pairing_text = ""
    vs.listening = listening


@action("phone.toggle_listening")
def toggle_phone_listening() -> None:
    set_phone_listening(not vii.app.view_state.phone_VS.listening)


@action("phone.set_status", issuer="service")
def set_phone_status(status: str) -> None:
    vii.app.view_state.phone_VS.status = status


@action("phone.start_pairing")
def start_pairing() -> None:
    # The page reads the pairing mode when it starts.
    set_phone_listening(False)
    vii.app.view_state.phone_VS.pairing = True
    set_phone_listening(True)


@action("phone.set_pairing_text", issuer="service")
def set_pairing_text(text: str) -> None:
    vs = vii.app.view_state.phone_VS
    # The page reports over HTTP, so the report can arrive after pairing was cancelled.
    if vs.pairing:
        vs.pairing_text = text


# The page keeps listening, but its pairing code no longer works.
@action("phone.end_pairing", issuer="service")
def end_pairing() -> None:
    vs = vii.app.view_state.phone_VS
    vs.pairing = False
    vs.pairing_text = ""


@action("phone.save_device", issuer="service")
def save_phone_device(device: dict) -> None:
    vs = vii.app.view_state.phone_VS
    cfg = vii.get_config()
    paired = cfg.phone.get("device")
    # A pairing replaces the phone. Otherwise only the paired phone's last seen time changes.
    if not vs.pairing and not (paired and paired["publicKey"] == device["publicKey"]):
        return
    cfg.phone = {**cfg.phone, "device": device}
    vii.update_config(cfg)
    end_pairing()


@action("phone.remove")
def remove_phone() -> None:
    cfg = vii.get_config()
    # Saved before the change, so vii does not lose a password that the server already uses.
    cfg.phone = {
        **cfg.phone,
        "device": None,
        "fcm_token": None,
        "new_password": secrets.token_urlsafe(18),
    }
    vii.update_config(cfg)
    # The running page still knows the removed phone. The new page logs in once more to change
    # the XMPP password, because the removed phone knows it too.
    set_phone_listening(False)
    set_phone_listening(True)


@action("phone.save_push_token", issuer="service")
def save_phone_push_token(token: str | None) -> None:
    cleaned = token.strip() if isinstance(token, str) and token.strip() else None
    cfg = vii.get_config()
    if cfg.phone.get("fcm_token") == cleaned:
        return
    cfg.phone = {**cfg.phone, "fcm_token": cleaned}
    vii.update_config(cfg)


@action("phone.set_fcm_service_account")
def set_fcm_service_account(path: str) -> None:
    cleaned = path.strip()
    cfg = vii.get_config()
    if cfg.phone.get("fcm_service_account", "") == cleaned:
        return
    cfg.phone = {**cfg.phone, "fcm_service_account": cleaned}
    vii.update_config(cfg)


@action("phone.set_auto_listen")
def set_phone_auto_listen(enabled: bool) -> None:
    flag = bool(enabled)
    cfg = vii.get_config()
    if bool(cfg.phone.get("auto_listen", False)) == flag:
        return
    cfg.phone = {**cfg.phone, "auto_listen": flag}
    vii.update_config(cfg)


@action("phone.password_changed", issuer="service")
def password_changed() -> None:
    cfg = vii.get_config()
    new_password = cfg.phone.get("new_password")
    if not new_password:
        return
    cfg.phone = {**cfg.phone, "password": new_password, "new_password": None}
    vii.update_config(cfg)
    # The page ran only for the change.
    if not cfg.phone.get("device") and not vii.app.view_state.phone_VS.pairing:
        set_phone_listening(False)
    set_phone_status("XMPP password changed")
