"""Per-driver EAR threshold calibration.

Open-eye EAR varies between people (eye shape, glasses, camera angle), so a
fixed threshold can be too strict for some drivers and too loose for others.
Calibration records EAR for a few seconds while the driver looks at the
camera with eyes open and sets the threshold to a fraction of that baseline.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

MIN_SAMPLES = 10


def threshold_from_samples(
    samples: Iterable[float],
    fraction: float = 0.75,
    min_samples: int = MIN_SAMPLES,
) -> float:
    """Return ``fraction * median(samples)``.

    The median ignores the occasional blink captured during calibration.
    Raises ``ValueError`` if there are too few samples to trust.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    values = np.asarray(list(samples), dtype=np.float64)
    if values.size < min_samples:
        raise ValueError(
            f"need at least {min_samples} EAR samples to calibrate, got {values.size}; "
            "make sure your face is visible during calibration"
        )
    return float(np.median(values) * fraction)
