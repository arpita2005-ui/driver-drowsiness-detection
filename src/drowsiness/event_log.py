"""CSV logging of alert events (one row per event, not per frame)."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from types import TracebackType

from .monitor import FrameStatus

FIELDS = ("timestamp", "event", "ear", "mar", "yawn_count")


class EventLogger:
    """Appends monitor events to a CSV file, writing a header for new files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(FIELDS)

    def log(self, status: FrameStatus, when: datetime | None = None) -> int:
        """Write one row per event in ``status``; return the number written."""
        if not status.events:
            return 0
        stamp = (when or datetime.now()).isoformat(timespec="milliseconds")
        for event in status.events:
            self._writer.writerow(
                (stamp, event, _fmt(status.ear), _fmt(status.mar), status.yawn_count)
            )
        self._file.flush()
        return len(status.events)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> EventLogger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"
