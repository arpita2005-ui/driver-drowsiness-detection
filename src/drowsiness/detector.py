"""Face detection and 68-point landmark extraction with dlib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .geometry import NUM_LANDMARKS

PREDICTOR_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"


class ModelNotFoundError(FileNotFoundError):
    """Raised when the dlib landmark model file is missing."""


class LandmarkDetector:
    """Wraps dlib's HOG face detector and 68-point shape predictor.

    Only the largest face in the frame is used, on the assumption that the
    driver is the person closest to the camera.
    """

    def __init__(self, predictor_path: str | Path, upsample: int = 0) -> None:
        path = Path(predictor_path)
        if not path.is_file():
            raise ModelNotFoundError(
                f"Landmark model not found at '{path}'.\n"
                f"Download {PREDICTOR_URL}, extract the .dat file and either place it at "
                f"'{path}' or pass its location with --predictor."
            )
        import dlib  # imported lazily so the core package works without dlib

        self._detector = dlib.get_frontal_face_detector()
        self._predictor = dlib.shape_predictor(str(path))
        self._upsample = upsample

    def detect(self, gray: NDArray[np.uint8]) -> NDArray[np.int32] | None:
        """Return a (68, 2) array of (x, y) landmarks for the largest face, or None."""
        faces = self._detector(gray, self._upsample)
        if len(faces) == 0:
            return None
        face = max(faces, key=lambda rect: rect.width() * rect.height())
        shape = self._predictor(gray, face)
        return np.array(
            [(shape.part(i).x, shape.part(i).y) for i in range(NUM_LANDMARKS)],
            dtype=np.int32,
        )
