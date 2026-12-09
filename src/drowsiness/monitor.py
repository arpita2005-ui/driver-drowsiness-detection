"""Frame-by-frame drowsiness state machine.

The monitor consumes one (EAR, MAR) pair per video frame and decides whether
the driver is drowsy (eyes closed for too long), currently yawning, or yawning
too often. It has no knowledge of video, landmarks or audio, which keeps it
easy to unit test with synthetic sequences.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class MonitorConfig:
    """Thresholds for :class:`DrowsinessMonitor`.

    Frame counts are in frames, so their real-time duration depends on the
    processing frame rate (e.g. 20 frames ~= 1 s at 20 FPS).
    """

    ear_threshold: float = 0.25
    ear_consec_frames: int = 20
    mar_threshold: float = 0.60
    mar_consec_frames: int = 15
    yawn_limit: int = 3
    yawn_window_s: float = 120.0
    yawn_alert_hold_s: float = 3.0

    def __post_init__(self) -> None:
        if self.ear_threshold <= 0:
            raise ValueError("ear_threshold must be positive")
        if self.mar_threshold <= 0:
            raise ValueError("mar_threshold must be positive")
        if self.ear_consec_frames < 1 or self.mar_consec_frames < 1:
            raise ValueError("consecutive frame counts must be at least 1")
        if self.yawn_limit < 1:
            raise ValueError("yawn_limit must be at least 1")
        if self.yawn_window_s <= 0 or self.yawn_alert_hold_s < 0:
            raise ValueError("yawn_window_s must be positive and yawn_alert_hold_s non-negative")


# Event names emitted in FrameStatus.events (also written to the CSV log).
DROWSY_START = "drowsy_start"
DROWSY_END = "drowsy_end"
YAWN = "yawn"
FREQUENT_YAWNING = "frequent_yawning"


@dataclass(frozen=True)
class FrameStatus:
    """Result of processing a single frame."""

    face_detected: bool
    ear: float | None
    mar: float | None
    eyes_closed_frames: int
    mouth_open_frames: int
    drowsy: bool
    yawning: bool
    frequent_yawning: bool
    yawn_count: int
    recent_yawns: int
    events: tuple[str, ...] = ()

    @property
    def alarm(self) -> bool:
        """True when the audible alarm should be playing."""
        return self.drowsy or self.frequent_yawning

    @property
    def label(self) -> str:
        """Short human-readable state, most severe first."""
        if self.drowsy:
            return "DROWSY"
        if self.frequent_yawning:
            return "FREQUENT YAWNING"
        if self.yawning:
            return "YAWNING"
        if not self.face_detected:
            return "NO FACE"
        return "AWAKE"


class DrowsinessMonitor:
    """Turns per-frame EAR/MAR values into drowsiness and yawn alerts.

    * Drowsy: EAR below ``ear_threshold`` for ``ear_consec_frames`` frames in a row.
      Stays active until the eyes reopen.
    * Yawn: MAR above ``mar_threshold`` for ``mar_consec_frames`` frames in a row.
      Each continuous mouth-open run counts as at most one yawn.
    * Frequent yawning: ``yawn_limit`` yawns within ``yawn_window_s`` seconds.
      The alert is held for ``yawn_alert_hold_s`` seconds, then the yawn window
      is cleared so the next alert needs a fresh set of yawns.
    """

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self.config = config or MonitorConfig()
        self._yawn_times: deque[float] = deque()
        self.reset()

    def reset(self) -> None:
        """Clear all counters, yawn history and active alerts."""
        self._closed_frames = 0
        self._open_mouth_frames = 0
        self._drowsy = False
        self._yawn_times.clear()
        self._yawn_count = 0
        self._yawn_alert_until: float | None = None

    @property
    def yawn_count(self) -> int:
        """Total yawns since the last reset."""
        return self._yawn_count

    def update(
        self,
        ear: float | None,
        mar: float | None,
        timestamp: float | None = None,
    ) -> FrameStatus:
        """Process one frame.

        Pass ``ear=None, mar=None`` when no face was found; this ends any
        eye-closure or mouth-open run in progress. ``timestamp`` is in seconds
        and defaults to ``time.monotonic()``; pass explicit values for video
        files or tests.
        """
        now = time.monotonic() if timestamp is None else timestamp
        cfg = self.config
        events: list[str] = []
        if ear is None or mar is None:
            face = eyes_closed = mouth_open = False
        else:
            face = True
            eyes_closed = ear < cfg.ear_threshold
            mouth_open = mar > cfg.mar_threshold

        # Eyes
        if eyes_closed:
            self._closed_frames += 1
        else:
            self._closed_frames = 0

        was_drowsy = self._drowsy
        self._drowsy = self._closed_frames >= cfg.ear_consec_frames
        if self._drowsy and not was_drowsy:
            events.append(DROWSY_START)
        elif was_drowsy and not self._drowsy:
            events.append(DROWSY_END)

        # Mouth
        if mouth_open:
            self._open_mouth_frames += 1
        else:
            self._open_mouth_frames = 0

        yawning = self._open_mouth_frames >= cfg.mar_consec_frames
        if self._open_mouth_frames == cfg.mar_consec_frames:
            self._register_yawn(now)
            events.append(YAWN)

        # Frequent yawning
        while self._yawn_times and now - self._yawn_times[0] > cfg.yawn_window_s:
            self._yawn_times.popleft()

        if self._yawn_alert_until is not None and now >= self._yawn_alert_until:
            self._yawn_alert_until = None
        if self._yawn_alert_until is None and len(self._yawn_times) >= cfg.yawn_limit:
            self._yawn_alert_until = now + cfg.yawn_alert_hold_s
            self._yawn_times.clear()
            events.append(FREQUENT_YAWNING)
        frequent = self._yawn_alert_until is not None

        return FrameStatus(
            face_detected=face,
            ear=ear,
            mar=mar,
            eyes_closed_frames=self._closed_frames,
            mouth_open_frames=self._open_mouth_frames,
            drowsy=self._drowsy,
            yawning=yawning,
            frequent_yawning=frequent,
            yawn_count=self._yawn_count,
            recent_yawns=len(self._yawn_times),
            events=tuple(events),
        )

    def _register_yawn(self, now: float) -> None:
        self._yawn_count += 1
        self._yawn_times.append(now)
