import numpy as np
import pytest

from drowsiness.geometry import (
    INNER_MOUTH,
    LEFT_EYE,
    RIGHT_EYE,
    eye_aspect_ratio,
    face_ratios,
    mouth_aspect_ratio,
)

# p1..p6: corners at x=0 and x=4, lids at y=+/-1 -> verticals 2 and 2, width 4.
OPEN_EYE = np.array([(0, 0), (1, 1), (3, 1), (4, 0), (3, -1), (1, -1)], dtype=float)
CLOSED_EYE = np.array([(0, 0), (1, 0), (3, 0), (4, 0), (3, 0), (1, 0)], dtype=float)

# q0..q7: corners at x=0 and x=4; openings 2, 3, 2 -> MAR = 7 / (3 * 4).
OPEN_MOUTH = np.array(
    [(0, 0), (1, 1), (2, 1.5), (3, 1), (4, 0), (3, -1), (2, -1.5), (1, -1)], dtype=float
)


def _rotate(points, degrees):
    theta = np.radians(degrees)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return points @ rot.T


def test_landmark_slices_cover_expected_points():
    assert len(range(68)[RIGHT_EYE]) == 6
    assert len(range(68)[LEFT_EYE]) == 6
    assert len(range(68)[INNER_MOUTH]) == 8
    assert (RIGHT_EYE.start, LEFT_EYE.start, INNER_MOUTH.start) == (36, 42, 60)


def test_ear_open_eye():
    assert eye_aspect_ratio(OPEN_EYE) == pytest.approx(0.5)


def test_ear_closed_eye_is_zero():
    assert eye_aspect_ratio(CLOSED_EYE) == pytest.approx(0.0)


def test_ear_accepts_lists():
    assert eye_aspect_ratio(OPEN_EYE.tolist()) == pytest.approx(0.5)


@pytest.mark.parametrize("scale", [0.1, 3.0, 50.0])
def test_ear_is_scale_invariant(scale):
    assert eye_aspect_ratio(OPEN_EYE * scale) == pytest.approx(0.5)


def test_ear_is_translation_and_rotation_invariant():
    moved = _rotate(OPEN_EYE, 30) + np.array([120.0, -45.0])
    assert eye_aspect_ratio(moved) == pytest.approx(0.5)


def test_ear_rejects_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        eye_aspect_ratio(OPEN_EYE[:5])


def test_ear_rejects_degenerate_eye():
    with pytest.raises(ValueError):
        eye_aspect_ratio(np.zeros((6, 2)))


def test_mar_open_mouth():
    assert mouth_aspect_ratio(OPEN_MOUTH) == pytest.approx(7 / 12)


def test_mar_closed_mouth_is_zero():
    closed = OPEN_MOUTH.copy()
    closed[:, 1] = 0
    assert mouth_aspect_ratio(closed) == pytest.approx(0.0)


def test_mar_is_rotation_and_scale_invariant():
    moved = _rotate(OPEN_MOUTH * 7.5, -20) + 300
    assert mouth_aspect_ratio(moved) == pytest.approx(7 / 12)


def test_mar_rejects_wrong_shape():
    with pytest.raises(ValueError):
        mouth_aspect_ratio(np.zeros((12, 2)))


def test_face_ratios_averages_both_eyes():
    landmarks = np.zeros((68, 2))
    landmarks[RIGHT_EYE] = OPEN_EYE + 100  # EAR 0.5
    narrow = OPEN_EYE.copy()
    narrow[[1, 2], 1] = 0.5
    narrow[[4, 5], 1] = -0.5
    landmarks[LEFT_EYE] = narrow + 200  # EAR 0.25
    landmarks[INNER_MOUTH] = OPEN_MOUTH + 300

    ear, mar = face_ratios(landmarks)
    assert ear == pytest.approx(0.375)
    assert mar == pytest.approx(7 / 12)


def test_face_ratios_requires_68_points():
    with pytest.raises(ValueError):
        face_ratios(np.zeros((5, 2)))
