from pathlib import Path

import pytest

from drowsiness.cli import (
    DEFAULT_PREDICTOR,
    monitor_config_from_args,
    parse_args,
    parse_source,
)
from drowsiness.monitor import MonitorConfig


def test_defaults_match_monitor_config():
    args = parse_args([])
    assert args.source == 0
    assert args.predictor == DEFAULT_PREDICTOR
    assert args.log_file is None
    assert not args.calibrate
    assert not args.no_sound
    assert monitor_config_from_args(args) == MonitorConfig()


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0", 0), ("2", 2), ("drive.mp4", "drive.mp4"), ("clips/night 01.avi", "clips/night 01.avi")],
)
def test_parse_source(text, expected):
    assert parse_source(text) == expected


def test_custom_thresholds_reach_monitor_config():
    args = parse_args([
        "--source", "test.mp4",
        "--ear-threshold", "0.21",
        "--ear-frames", "30",
        "--mar-threshold", "0.7",
        "--mar-frames", "12",
        "--yawn-limit", "4",
        "--yawn-window", "300",
    ])
    config = monitor_config_from_args(args)
    assert args.source == "test.mp4"
    assert config.ear_threshold == pytest.approx(0.21)
    assert config.ear_consec_frames == 30
    assert config.mar_threshold == pytest.approx(0.7)
    assert config.mar_consec_frames == 12
    assert config.yawn_limit == 4
    assert config.yawn_window_s == pytest.approx(300)


def test_io_and_calibration_flags():
    args = parse_args([
        "--predictor", "weights/model.dat",
        "--log-file", "logs/events.csv",
        "--no-sound",
        "--width", "480",
        "--calibrate",
        "--calibration-seconds", "3",
        "--calibration-fraction", "0.8",
    ])
    assert args.predictor == Path("weights/model.dat")
    assert args.log_file == Path("logs/events.csv")
    assert args.no_sound
    assert args.width == 480
    assert args.calibrate
    assert args.calibration_seconds == pytest.approx(3)
    assert args.calibration_fraction == pytest.approx(0.8)


@pytest.mark.parametrize(
    "argv",
    [
        ["--ear-threshold", "-0.1"],
        ["--ear-threshold", "nan"],
        ["--mar-threshold", "0"],
        ["--ear-frames", "0"],
        ["--yawn-limit", "-2"],
        ["--calibration-fraction", "1.5"],
        ["--width", "abc"],
    ],
)
def test_invalid_values_exit(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)
    assert exc.value.code == 2
    assert "error" in capsys.readouterr().err
