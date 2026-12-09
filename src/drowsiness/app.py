"""Application entry point: capture loop, overlay, alarm and logging.

OpenCV and dlib are imported inside :func:`main` so that the rest of the
package (geometry, monitor, CLI) can be imported and tested without them.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .alarm import Alarm, select_backend
from .calibration import threshold_from_samples
from .cli import monitor_config_from_args, parse_args
from .event_log import EventLogger
from .geometry import face_ratios
from .monitor import DrowsinessMonitor, FrameStatus, MonitorConfig

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .detector import LandmarkDetector

WINDOW = "Driver Drowsiness Detection"
QUIT_KEYS = {ord("q"), 27}  # q or Esc
RESET_KEY = ord("r")


class FpsMeter:
    """Exponentially smoothed frames-per-second estimate."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self.fps = 0.0
        self._last: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None and now > self._last:
            instant = 1.0 / (now - self._last)
            self.fps = instant if self.fps == 0.0 else (
                self.smoothing * self.fps + (1 - self.smoothing) * instant
            )
        self._last = now
        return self.fps


def _read_frame(cv2: Any, cap: Any, width: int) -> NDArray[np.uint8] | None:
    ok, frame = cap.read()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if w != width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return frame


def _landmarks(cv2: Any, detector: LandmarkDetector,
               frame: NDArray[np.uint8]) -> NDArray[np.int32] | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return detector.detect(gray)


def _window_closed(cv2: Any) -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def calibrate(cv2: Any, cap: Any, detector: LandmarkDetector,
              args: argparse.Namespace) -> float | None:
    """Sample open-eye EAR and return a threshold.

    Returns ``None`` if the user quits or the video ends during calibration.
    Raises ``ValueError`` if too few faces were seen to calibrate.
    """
    from . import overlay

    samples: list[float] = []
    end = time.monotonic() + args.calibration_seconds
    while (remaining := end - time.monotonic()) > 0:
        frame = _read_frame(cv2, cap, args.width)
        if frame is None:
            return None
        landmarks = _landmarks(cv2, detector, frame)
        if landmarks is not None:
            samples.append(face_ratios(landmarks)[0])
        overlay.draw_calibration(frame, remaining, len(samples))
        cv2.imshow(WINDOW, frame)
        if (cv2.waitKey(1) & 0xFF) in QUIT_KEYS or _window_closed(cv2):
            return None
    return threshold_from_samples(samples, args.calibration_fraction)


def _report(status: FrameStatus) -> None:
    clock = datetime.now().strftime("%H:%M:%S")
    for event in status.events:
        ear = "--" if status.ear is None else f"{status.ear:.3f}"
        mar = "--" if status.mar is None else f"{status.mar:.3f}"
        print(f"[{clock}] {event:<16} EAR={ear} MAR={mar} yawns={status.yawn_count}")


def run(cv2: Any, cap: Any, detector: LandmarkDetector, config: MonitorConfig,
        args: argparse.Namespace, alarm: Alarm, logger: EventLogger | None) -> None:
    """Main capture loop; returns when the video ends or the user quits."""
    from . import overlay

    monitor = DrowsinessMonitor(config)
    fps = FpsMeter()
    from_file = isinstance(args.source, str)

    while True:
        frame = _read_frame(cv2, cap, args.width)
        if frame is None:
            break
        # Video files are timed by their own clock so the yawn window matches the footage.
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if from_file else time.monotonic()

        landmarks = _landmarks(cv2, detector, frame)
        if landmarks is None:
            status = monitor.update(None, None, timestamp)
        else:
            ear, mar = face_ratios(landmarks)
            status = monitor.update(ear, mar, timestamp)

        alarm.update(status.alarm)
        if status.events:
            _report(status)
            if logger is not None:
                logger.log(status)

        if landmarks is not None:
            overlay.draw_landmarks(frame, landmarks, status)
        overlay.draw_hud(frame, status, config, fps.tick())
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in QUIT_KEYS or _window_closed(cv2):
            break
        if key == RESET_KEY:
            monitor.reset()
            alarm.stop()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = monitor_config_from_args(args)

    from .detector import LandmarkDetector, ModelNotFoundError

    try:
        detector = LandmarkDetector(args.predictor)
    except ModelNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ImportError:
        print("dlib is not installed. See the README for installation instructions.",
              file=sys.stderr)
        return 2

    try:
        import cv2
    except ImportError:
        print("OpenCV is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Error: could not open video source {args.source!r}", file=sys.stderr)
        return 1

    alarm = Alarm(select_backend(enabled=not args.no_sound))
    logger = EventLogger(args.log_file) if args.log_file else None
    print(f"Audio: {alarm.backend.name}. Press 'q' or Esc to quit, 'r' to reset counters.")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        if args.calibrate:
            try:
                threshold = calibrate(cv2, cap, detector, args)
            except ValueError as exc:
                print(f"Calibration failed: {exc}. Using EAR threshold "
                      f"{config.ear_threshold:.3f}.", file=sys.stderr)
            else:
                if threshold is None:
                    print("Calibration cancelled before it finished.")
                    return 0
                config = replace(config, ear_threshold=threshold)
                print(f"Calibrated EAR threshold: {threshold:.3f}")
        run(cv2, cap, detector, config, args, alarm, logger)
    except KeyboardInterrupt:
        pass
    finally:
        alarm.stop()
        cap.release()
        cv2.destroyAllWindows()
        if logger is not None:
            logger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
