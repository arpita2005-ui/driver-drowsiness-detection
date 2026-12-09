"""Drawing helpers for the on-screen overlay (OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from .geometry import INNER_MOUTH, LEFT_EYE, RIGHT_EYE
from .monitor import FrameStatus, MonitorConfig

# BGR colours
GREEN = (80, 200, 80)
YELLOW = (0, 215, 255)
RED = (40, 40, 220)
WHITE = (255, 255, 255)
GREY = (170, 170, 170)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(frame: NDArray[np.uint8], text: str, org: tuple[int, int],
          color: tuple[int, int, int] = WHITE, scale: float = 0.55) -> None:
    # Dark outline keeps text readable on bright backgrounds.
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def draw_landmarks(frame: NDArray[np.uint8], landmarks: NDArray[np.int32],
                   status: FrameStatus) -> None:
    """Outline both eyes and the inner mouth, coloured by their current state."""
    eye_color = RED if status.eyes_closed_frames else GREEN
    mouth_color = YELLOW if status.mouth_open_frames else GREEN
    for region, color in ((LEFT_EYE, eye_color), (RIGHT_EYE, eye_color), (INNER_MOUTH, mouth_color)):
        hull = cv2.convexHull(landmarks[region])
        cv2.drawContours(frame, [hull], -1, color, 1)


def draw_hud(frame: NDArray[np.uint8], status: FrameStatus, config: MonitorConfig,
             fps: float) -> None:
    """Metrics panel (top-left), FPS (top-right) and alert banner (bottom)."""
    w = frame.shape[1]

    ear = "--" if status.ear is None else f"{status.ear:.3f}"
    mar = "--" if status.mar is None else f"{status.mar:.3f}"
    state_color = RED if status.alarm else YELLOW if status.yawning else GREEN
    if not status.face_detected and not status.alarm:
        state_color = GREY

    lines = [
        (f"EAR {ear}  (< {config.ear_threshold:.3f})", WHITE),
        (f"MAR {mar}  (> {config.mar_threshold:.3f})", WHITE),
        (f"Yawns {status.yawn_count}  (recent {status.recent_yawns}/{config.yawn_limit})", WHITE),
        (f"Status: {status.label}", state_color),
    ]
    for i, (line, color) in enumerate(lines):
        _text(frame, line, (10, 24 + i * 22), color)

    fps_text = f"FPS {fps:4.1f}"
    (tw, _), _ = cv2.getTextSize(fps_text, FONT, 0.55, 1)
    _text(frame, fps_text, (w - tw - 10, 24))

    if status.alarm:
        message = "DROWSINESS ALERT - WAKE UP!" if status.drowsy else "FREQUENT YAWNING - TAKE A BREAK"
        draw_banner(frame, message, RED)
    elif status.yawning:
        draw_banner(frame, "Yawn detected", YELLOW, text_color=(0, 0, 0))


def draw_banner(frame: NDArray[np.uint8], message: str, color: tuple[int, int, int],
                text_color: tuple[int, int, int] = WHITE) -> None:
    """Filled bar across the bottom of the frame with centred text."""
    h, w = frame.shape[:2]
    bar_h = 44
    cv2.rectangle(frame, (0, h - bar_h), (w, h), color, -1)
    (tw, th), _ = cv2.getTextSize(message, FONT, 0.8, 2)
    org = ((w - tw) // 2, h - (bar_h - th) // 2)
    cv2.putText(frame, message, org, FONT, 0.8, text_color, 2, cv2.LINE_AA)


def draw_calibration(frame: NDArray[np.uint8], remaining_s: float, samples: int) -> None:
    """Instructions shown while the open-eye baseline is being recorded."""
    draw_banner(frame, f"Calibrating: keep eyes open ({remaining_s:.0f}s)", YELLOW, text_color=(0, 0, 0))
    _text(frame, f"Samples: {samples}", (10, 24))
