"""Application-layer checks that run without OpenCV, dlib or a webcam."""

import subprocess
import sys
from pathlib import Path

import pytest

from drowsiness.app import main
from drowsiness.detector import LandmarkDetector, ModelNotFoundError

SRC = Path(__file__).resolve().parents[1] / "src"


def test_importing_app_does_not_import_cv2_or_dlib():
    code = (
        "import sys, drowsiness, drowsiness.app, drowsiness.cli, drowsiness.detector; "
        "heavy = {'cv2', 'dlib', 'pygame', 'simpleaudio'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=SRC,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_missing_model_gives_download_hint(tmp_path):
    missing = tmp_path / "shape_predictor_68_face_landmarks.dat"
    with pytest.raises(ModelNotFoundError) as exc:
        LandmarkDetector(missing)
    message = str(exc.value)
    assert "dlib.net" in message
    assert "--predictor" in message
    assert isinstance(exc.value, FileNotFoundError)


def test_main_exits_with_error_when_model_missing(tmp_path, capsys):
    code = main(["--predictor", str(tmp_path / "missing.dat"), "--no-sound"])
    assert code == 2
    err = capsys.readouterr().err
    assert "Landmark model not found" in err
    assert "shape_predictor_68_face_landmarks.dat.bz2" in err
