"""Non-blocking audible alarm.

The alarm tone is synthesised with numpy, so no audio files ship with the
project. Playback runs on a daemon thread and loops until :meth:`Alarm.stop`
is called, keeping the video loop free.

Audio backends are tried in order: pygame, simpleaudio, then the terminal
bell. ``NullBackend`` gives a visual-only mode (``--no-sound``).
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

DEFAULT_SAMPLE_RATE = 44_100
_POLL_S = 0.02


def generate_tone(
    frequency: float = 880.0,
    duration_s: float = 0.4,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    volume: float = 0.5,
    fade_s: float = 0.01,
) -> NDArray[np.int16]:
    """Return a mono 16-bit sine tone with short linear fades to avoid clicks."""
    if frequency <= 0 or duration_s <= 0 or sample_rate <= 0:
        raise ValueError("frequency, duration_s and sample_rate must be positive")
    if not 0.0 <= volume <= 1.0:
        raise ValueError("volume must be between 0 and 1")

    n = int(round(duration_s * sample_rate))
    t = np.arange(n) / sample_rate
    wave = np.sin(2 * np.pi * frequency * t)

    fade = min(int(fade_s * sample_rate), n // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade)
        wave[:fade] *= ramp
        wave[-fade:] *= ramp[::-1]

    return (wave * volume * np.iinfo(np.int16).max).astype(np.int16)


class AudioBackend(Protocol):
    name: str
    sample_rate: int

    def play(self, samples: NDArray[np.int16], stop: threading.Event) -> None:
        """Play ``samples`` and return when finished or when ``stop`` is set."""
        ...


class PygameBackend:
    name = "pygame"

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        self._pygame = pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=sample_rate, size=-16, channels=1)
        # The device may not honour the requested format, so read it back.
        self.sample_rate, _, self._channels = pygame.mixer.get_init()

    def play(self, samples: NDArray[np.int16], stop: threading.Event) -> None:
        data = samples if self._channels == 1 else np.repeat(samples[:, None], self._channels, axis=1)
        sound = self._pygame.sndarray.make_sound(np.ascontiguousarray(data))
        channel = sound.play()
        while channel is not None and channel.get_busy() and not stop.is_set():
            stop.wait(_POLL_S)
        sound.stop()


class SimpleaudioBackend:
    name = "simpleaudio"

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        import simpleaudio

        self._sa = simpleaudio
        self.sample_rate = sample_rate

    def play(self, samples: NDArray[np.int16], stop: threading.Event) -> None:
        handle = self._sa.play_buffer(samples.tobytes(), 1, 2, self.sample_rate)
        while handle.is_playing() and not stop.is_set():
            stop.wait(_POLL_S)
        handle.stop()


class BellBackend:
    """Terminal bell; works almost everywhere but is easy to miss."""

    name = "terminal bell"

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate

    def play(self, samples: NDArray[np.int16], stop: threading.Event) -> None:
        sys.stdout.write("\a")
        sys.stdout.flush()
        stop.wait(len(samples) / self.sample_rate)


class NullBackend:
    """Silent backend for visual-only alerts."""

    name = "none (visual only)"

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate

    def play(self, samples: NDArray[np.int16], stop: threading.Event) -> None:
        stop.wait(len(samples) / self.sample_rate)


def select_backend(enabled: bool = True) -> AudioBackend:
    """Return the first audio backend that initialises successfully."""
    if not enabled:
        return NullBackend()
    for backend_cls in (PygameBackend, SimpleaudioBackend):
        try:
            return backend_cls()
        except Exception:  # missing package or no audio device
            continue
    return BellBackend()


class Alarm:
    """Repeating beep that plays on a background thread.

    Call :meth:`update` once per frame with whether the alarm should sound;
    it starts and stops the playback thread only on changes.
    """

    def __init__(
        self,
        backend: AudioBackend | None = None,
        frequency: float = 880.0,
        beep_s: float = 0.4,
        gap_s: float = 0.15,
    ) -> None:
        self._backend = backend
        self._frequency = frequency
        self._beep_s = beep_s
        self._gap_s = gap_s
        self._tone: NDArray[np.int16] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def backend(self) -> AudioBackend:
        if self._backend is None:
            self._backend = select_backend()
        return self._backend

    @property
    def is_playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def update(self, active: bool) -> None:
        if active and not self.is_playing:
            self.start()
        elif not active and self.is_playing:
            self.stop()

    def start(self) -> None:
        if self.is_playing:
            return
        backend = self.backend
        if self._tone is None:
            self._tone = generate_tone(self._frequency, self._beep_s, backend.sample_rate)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="alarm", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None

    def _run(self) -> None:
        assert self._tone is not None
        while not self._stop.is_set():
            try:
                self.backend.play(self._tone, self._stop)
            except Exception as exc:  # audio device lost mid-run, etc.
                print(f"Audio playback failed ({exc}); using terminal bell.", file=sys.stderr)
                self._backend = BellBackend(self.backend.sample_rate)
            self._stop.wait(self._gap_s)
