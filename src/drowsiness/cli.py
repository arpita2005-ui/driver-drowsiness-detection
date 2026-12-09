"""Command-line interface definition (argparse only, no heavy imports)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .monitor import MonitorConfig

DEFAULT_PREDICTOR = Path("models") / "shape_predictor_68_face_landmarks.dat"
_DEFAULTS = MonitorConfig()


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:  # also rejects NaN
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {text}")
    return value


def _fraction(text: str) -> float:
    value = float(text)
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def parse_source(text: str) -> int | str:
    """Interpret ``--source``: an integer selects a camera, anything else is a file path."""
    return int(text) if text.strip().isdigit() else text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drowsiness-detect",
        description="Real-time driver drowsiness and yawn detection from a webcam or video file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    io = parser.add_argument_group("input / output")
    io.add_argument("--source", type=parse_source, default=0,
                    help="camera index or path to a video file")
    io.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR,
                    help="path to dlib's shape_predictor_68_face_landmarks.dat")
    io.add_argument("--width", type=_positive_int, default=640,
                    help="resize frames to this width before processing (smaller is faster)")
    io.add_argument("--log-file", type=Path, default=None,
                    help="append alert events to this CSV file")
    io.add_argument("--no-sound", action="store_true",
                    help="visual alerts only, do not play the alarm")

    eyes = parser.add_argument_group("eye closure")
    eyes.add_argument("--ear-threshold", type=_positive_float, default=_DEFAULTS.ear_threshold,
                      help="eyes count as closed when EAR is below this value")
    eyes.add_argument("--ear-frames", type=_positive_int, default=_DEFAULTS.ear_consec_frames,
                      help="consecutive closed-eye frames before the drowsiness alarm")

    mouth = parser.add_argument_group("yawning")
    mouth.add_argument("--mar-threshold", type=_positive_float, default=_DEFAULTS.mar_threshold,
                       help="mouth counts as wide open when MAR is above this value")
    mouth.add_argument("--mar-frames", type=_positive_int, default=_DEFAULTS.mar_consec_frames,
                       help="consecutive open-mouth frames that count as a yawn")
    mouth.add_argument("--yawn-limit", type=_positive_int, default=_DEFAULTS.yawn_limit,
                       help="number of yawns within --yawn-window that triggers an alert")
    mouth.add_argument("--yawn-window", type=_positive_float, default=_DEFAULTS.yawn_window_s,
                       help="sliding window for counting yawns, in seconds")

    cal = parser.add_argument_group("calibration")
    cal.add_argument("--calibrate", action="store_true",
                     help="measure your open-eye EAR at start-up and derive the EAR threshold")
    cal.add_argument("--calibration-seconds", type=_positive_float, default=5.0,
                     help="how long to sample open-eye EAR")
    cal.add_argument("--calibration-fraction", type=_fraction, default=0.75,
                     help="EAR threshold = this fraction x median open-eye EAR")

    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def monitor_config_from_args(args: argparse.Namespace) -> MonitorConfig:
    return MonitorConfig(
        ear_threshold=args.ear_threshold,
        ear_consec_frames=args.ear_frames,
        mar_threshold=args.mar_threshold,
        mar_consec_frames=args.mar_frames,
        yawn_limit=args.yawn_limit,
        yawn_window_s=args.yawn_window,
    )
