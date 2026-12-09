import pytest

from drowsiness.calibration import threshold_from_samples


def test_threshold_is_fraction_of_median():
    samples = [0.30, 0.31, 0.29, 0.30, 0.32, 0.28, 0.30, 0.31, 0.29, 0.30]
    assert threshold_from_samples(samples, fraction=0.75) == pytest.approx(0.225)


def test_blinks_during_calibration_barely_move_threshold():
    samples = [0.30] * 20 + [0.05, 0.04]  # two blink frames
    assert threshold_from_samples(samples, fraction=0.8) == pytest.approx(0.24)


def test_too_few_samples_raises():
    with pytest.raises(ValueError, match="at least"):
        threshold_from_samples([0.3, 0.3, 0.3])


@pytest.mark.parametrize("fraction", [0.0, 1.0, 1.2, -0.5])
def test_invalid_fraction_raises(fraction):
    with pytest.raises(ValueError):
        threshold_from_samples([0.3] * 20, fraction=fraction)


def test_accepts_generator():
    assert threshold_from_samples((0.4 for _ in range(15)), fraction=0.5) == pytest.approx(0.2)
