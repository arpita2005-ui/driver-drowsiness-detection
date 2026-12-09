import threading
import time

import numpy as np
import pytest

from drowsiness.alarm import Alarm, BellBackend, NullBackend, generate_tone, select_backend


class FakeBackend:
    """Records play calls and blocks like a real device until stopped."""

    name = "fake"
    sample_rate = 8_000

    def __init__(self, fail=False):
        self.plays = 0
        self.fail = fail
        self.started = threading.Event()

    def play(self, samples, stop):
        self.plays += 1
        self.started.set()
        if self.fail:
            raise RuntimeError("device unplugged")
        stop.wait(len(samples) / self.sample_rate)


def test_tone_shape_dtype_and_level():
    tone = generate_tone(frequency=440, duration_s=0.5, sample_rate=8000, volume=0.5)
    assert tone.dtype == np.int16
    assert tone.shape == (4000,)
    peak = np.abs(tone).max()
    assert 0.45 * 32767 < peak <= 0.5 * 32767


def test_tone_fades_in_and_out():
    tone = generate_tone(duration_s=0.2, sample_rate=8000, fade_s=0.01)
    assert tone[0] == 0
    assert abs(int(tone[-1])) < 100


def test_tone_frequency():
    sr, freq = 8000, 500
    tone = generate_tone(frequency=freq, duration_s=1.0, sample_rate=sr, fade_s=0)
    spectrum = np.abs(np.fft.rfft(tone))
    assert np.fft.rfftfreq(len(tone), 1 / sr)[spectrum.argmax()] == pytest.approx(freq)


@pytest.mark.parametrize("kwargs", [{"frequency": 0}, {"duration_s": -1}, {"volume": 1.5}])
def test_tone_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        generate_tone(**kwargs)


def test_select_backend_disabled_is_silent():
    assert isinstance(select_backend(enabled=False), NullBackend)


def test_alarm_plays_in_background_and_stops():
    backend = FakeBackend()
    alarm = Alarm(backend, beep_s=0.2, gap_s=0.05)

    t0 = time.perf_counter()
    alarm.update(True)
    assert time.perf_counter() - t0 < 0.1  # did not block the caller
    assert backend.started.wait(1.0)
    assert alarm.is_playing

    alarm.update(False)
    assert not alarm.is_playing


def test_alarm_update_is_idempotent():
    backend = FakeBackend()
    alarm = Alarm(backend, beep_s=0.1, gap_s=0.01)
    alarm.update(True)
    first_thread = alarm._thread
    alarm.update(True)
    assert alarm._thread is first_thread
    alarm.stop()
    alarm.stop()  # stopping twice is harmless
    assert not alarm.is_playing


def test_alarm_falls_back_to_bell_when_backend_fails(capsys):
    alarm = Alarm(FakeBackend(fail=True), beep_s=0.05, gap_s=0.01)
    alarm.start()
    deadline = time.monotonic() + 1.0
    while not isinstance(alarm.backend, BellBackend) and time.monotonic() < deadline:
        time.sleep(0.01)
    alarm.stop()
    assert isinstance(alarm.backend, BellBackend)
    assert "terminal bell" in capsys.readouterr().err
