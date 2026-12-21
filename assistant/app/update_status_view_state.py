"""Qt ViewState mirroring sivkit.updater.UpdateStatus for QML and tray bindings."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from sivkit.platform.qt_widgets import Property
from sivkit.updater import UpdateStatus

_ACTIONABLE_STATES = frozenset({"update_available", "restart_required", "dirty", "updating"})


class UpdateStatusViewState(QObject):
    """Observable update status exposed to QML (`updateStatusVS`) and the tray menu."""

    status_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = "checking"
        self._message = ""
        self._running_version = ""
        self._running_short_commit = ""
        self._latest_short_commit = ""
        self._branch = ""
        self._commit_summary = ""
        self._behind = 0
        self._dirty = False
        self._can_apply = False
        self._updating = False
        self._error = ""

    def apply_status(self, status: UpdateStatus) -> None:
        changed = (
            self._state != status.state
            or self._message != status.message
            or self._running_version != status.running_version
            or self._running_short_commit != status.running_short_commit
            or self._latest_short_commit != status.latest_short_commit
            or self._branch != status.branch
            or self._commit_summary != status.commit_summary
            or self._behind != status.behind
            or self._dirty != status.dirty
            or self._can_apply != status.can_apply
            or self._updating != status.updating
            or self._error != status.error
        )
        if not changed:
            return
        self._state = status.state
        self._message = status.message
        self._running_version = status.running_version
        self._running_short_commit = status.running_short_commit
        self._latest_short_commit = status.latest_short_commit
        self._branch = status.branch
        self._commit_summary = status.commit_summary
        self._behind = status.behind
        self._dirty = status.dirty
        self._can_apply = status.can_apply
        self._updating = status.updating
        self._error = status.error
        self.status_changed.emit()

    @Property(str, notify=status_changed)
    def state(self) -> str:
        return self._state

    @Property(str, notify=status_changed)
    def message(self) -> str:
        return self._message

    @Property(str, notify=status_changed)
    def running_version(self) -> str:
        return self._running_version

    @Property(str, notify=status_changed)
    def running_short_commit(self) -> str:
        return self._running_short_commit

    @Property(str, notify=status_changed)
    def latest_short_commit(self) -> str:
        return self._latest_short_commit

    @Property(str, notify=status_changed)
    def branch(self) -> str:
        return self._branch

    @Property(str, notify=status_changed)
    def commit_summary(self) -> str:
        return self._commit_summary

    @Property(int, notify=status_changed)
    def behind(self) -> int:
        return self._behind

    @Property(bool, notify=status_changed)
    def dirty(self) -> bool:
        return self._dirty

    @Property(bool, notify=status_changed)
    def can_apply(self) -> bool:
        return self._can_apply

    @Property(bool, notify=status_changed)
    def updating(self) -> bool:
        return self._updating

    @Property(str, notify=status_changed)
    def error(self) -> str:
        return self._error

    @Property(bool, notify=status_changed)
    def has_action(self) -> bool:
        return self._state in _ACTIONABLE_STATES
