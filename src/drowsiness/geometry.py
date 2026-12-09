"""Eye and mouth aspect ratios computed from 68-point facial landmarks.

Indices follow the iBUG 300-W annotation used by dlib's
``shape_predictor_68_face_landmarks.dat`` (0-based). "Right" and "left" are
from the subject's point of view, so the right eye appears on the left side
of a non-mirrored image.

This module depends only on numpy so it can be tested without OpenCV or dlib.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

RIGHT_EYE = slice(36, 42)
LEFT_EYE = slice(42, 48)
OUTER_MOUTH = slice(48, 60)
INNER_MOUTH = slice(60, 68)

NUM_LANDMARKS = 68


def _as_points(points: ArrayLike, expected: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape != (expected, 2):
        raise ValueError(f"{name} must have shape ({expected}, 2), got {arr.shape}")
    return arr


def _dist(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(eye: ArrayLike) -> float:
    """Eye Aspect Ratio (EAR) of a single eye.

    ``eye`` holds the six eye landmarks p1..p6 in dlib order: p1 and p4 are
    the corners, p2/p3 lie on the upper lid and p6/p5 on the lower lid.

        EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

    EAR stays roughly constant while the eye is open and drops towards zero
    as it closes (Soukupová & Čech, 2016).
    """
    p = _as_points(eye, 6, "eye")
    horizontal = _dist(p[0], p[3])
    if horizontal == 0.0:
        raise ValueError("eye corners coincide; cannot compute EAR")
    vertical = _dist(p[1], p[5]) + _dist(p[2], p[4])
    return vertical / (2.0 * horizontal)


def mouth_aspect_ratio(inner_mouth: ArrayLike) -> float:
    """Mouth Aspect Ratio (MAR) from the eight inner-lip landmarks (60-67).

    With q0..q7 the inner-lip points (q0 and q4 are the mouth corners,
    q1..q3 the upper lip, q7..q5 the lower lip):

        MAR = (|q1 - q7| + |q2 - q6| + |q3 - q5|) / (3 * |q0 - q4|)

    i.e. mean mouth opening divided by mouth width. The inner contour is used
    because it is ~0 for a closed mouth regardless of lip thickness.
    """
    q = _as_points(inner_mouth, 8, "inner_mouth")
    horizontal = _dist(q[0], q[4])
    if horizontal == 0.0:
        raise ValueError("mouth corners coincide; cannot compute MAR")
    vertical = _dist(q[1], q[7]) + _dist(q[2], q[6]) + _dist(q[3], q[5])
    return vertical / (3.0 * horizontal)


def face_ratios(landmarks: ArrayLike) -> tuple[float, float]:
    """Return ``(ear, mar)`` for a full set of 68 landmarks.

    EAR is the mean of both eyes, which is less noisy than either eye alone.
    """
    pts = _as_points(landmarks, NUM_LANDMARKS, "landmarks")
    ear = (eye_aspect_ratio(pts[LEFT_EYE]) + eye_aspect_ratio(pts[RIGHT_EYE])) / 2.0
    mar = mouth_aspect_ratio(pts[INNER_MOUTH])
    return ear, mar
