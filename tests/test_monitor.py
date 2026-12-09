import pytest

from drowsiness.monitor import (
    DROWSY_END,
    DROWSY_START,
    FREQUENT_YAWNING,
    YAWN,
    DrowsinessMonitor,
    MonitorConfig,
)

OPEN_EAR, CLOSED_EAR = 0.32, 0.15
CLOSED_MAR, YAWN_MAR = 0.05, 0.80
FPS = 30.0


def make_monitor(**overrides):
    params = dict(
        ear_threshold=0.25,
        ear_consec_frames=5,
        mar_threshold=0.6,
        mar_consec_frames=4,
        yawn_limit=3,
        yawn_window_s=60.0,
        yawn_alert_hold_s=2.0,
    )
    params.update(overrides)
    return DrowsinessMonitor(MonitorConfig(**params))


class Clock:
    """Feeds frames to a monitor with evenly spaced timestamps."""

    def __init__(self, monitor, fps=FPS):
        self.monitor = monitor
        self.t = 0.0
        self.dt = 1.0 / fps

    def feed(self, ear, mar, n=1):
        statuses = []
        for _ in range(n):
            statuses.append(self.monitor.update(ear, mar, self.t))
            self.t += self.dt
        return statuses

    def wait(self, seconds):
        self.t += seconds

    def yawn(self, frames=4):
        statuses = self.feed(OPEN_EAR, YAWN_MAR, frames)
        statuses += self.feed(OPEN_EAR, CLOSED_MAR)
        return statuses


def events(statuses):
    return [e for s in statuses for e in s.events]


# --- eyes -----------------------------------------------------------------

def test_awake_driver_triggers_nothing():
    clock = Clock(make_monitor())
    statuses = clock.feed(OPEN_EAR, CLOSED_MAR, 100)
    assert not any(s.alarm or s.yawning for s in statuses)
    assert statuses[-1].label == "AWAKE"


def test_drowsy_after_exactly_n_closed_frames():
    clock = Clock(make_monitor(ear_consec_frames=5))
    statuses = clock.feed(CLOSED_EAR, CLOSED_MAR, 5)
    assert [s.drowsy for s in statuses] == [False, False, False, False, True]
    assert statuses[-1].events == (DROWSY_START,)
    assert statuses[-1].alarm
    assert statuses[-1].label == "DROWSY"


def test_drowsy_start_emitted_once_while_eyes_stay_closed():
    clock = Clock(make_monitor())
    statuses = clock.feed(CLOSED_EAR, CLOSED_MAR, 30)
    assert events(statuses) == [DROWSY_START]
    assert all(s.drowsy for s in statuses[4:])


def test_blinks_do_not_trigger_alarm():
    clock = Clock(make_monitor(ear_consec_frames=5))
    statuses = []
    for _ in range(10):
        statuses += clock.feed(CLOSED_EAR, CLOSED_MAR, 4)
        statuses += clock.feed(OPEN_EAR, CLOSED_MAR, 1)
    assert not any(s.drowsy for s in statuses)


def test_alert_clears_when_eyes_reopen():
    clock = Clock(make_monitor())
    clock.feed(CLOSED_EAR, CLOSED_MAR, 10)
    status = clock.feed(OPEN_EAR, CLOSED_MAR)[0]
    assert not status.drowsy
    assert not status.alarm
    assert status.events == (DROWSY_END,)
    assert status.eyes_closed_frames == 0


def test_ear_equal_to_threshold_counts_as_open():
    clock = Clock(make_monitor(ear_threshold=0.25))
    statuses = clock.feed(0.25, CLOSED_MAR, 20)
    assert statuses[-1].eyes_closed_frames == 0


# --- yawns ----------------------------------------------------------------

def test_yawn_counted_once_per_mouth_opening():
    clock = Clock(make_monitor(mar_consec_frames=4))
    statuses = clock.feed(OPEN_EAR, YAWN_MAR, 40)
    assert events(statuses) == [YAWN]
    assert statuses[-1].yawn_count == 1
    assert [s.yawning for s in statuses[:5]] == [False, False, False, True, True]
    assert statuses[3].label == "YAWNING"


def test_short_mouth_opening_is_not_a_yawn():
    clock = Clock(make_monitor(mar_consec_frames=4))
    statuses = []
    for _ in range(5):  # e.g. talking
        statuses += clock.feed(OPEN_EAR, YAWN_MAR, 3)
        statuses += clock.feed(OPEN_EAR, CLOSED_MAR, 2)
    assert statuses[-1].yawn_count == 0
    assert not any(s.yawning for s in statuses)


def test_separate_yawns_are_counted():
    clock = Clock(make_monitor(yawn_limit=10))
    for _ in range(3):
        clock.yawn()
    assert clock.monitor.yawn_count == 3


def test_single_yawn_does_not_sound_alarm():
    clock = Clock(make_monitor())
    status = clock.yawn()[3]
    assert status.yawning
    assert not status.alarm


# --- frequent-yawning window ----------------------------------------------

def test_frequent_yawning_within_window():
    clock = Clock(make_monitor(yawn_limit=3, yawn_window_s=60))
    statuses = []
    for _ in range(3):
        statuses += clock.yawn()
        clock.wait(10)
    assert events(statuses).count(FREQUENT_YAWNING) == 1
    alert = next(s for s in statuses if FREQUENT_YAWNING in s.events)
    assert alert.frequent_yawning
    assert alert.alarm
    assert alert.label == "FREQUENT YAWNING"


def test_yawns_spread_beyond_window_do_not_alert():
    clock = Clock(make_monitor(yawn_limit=3, yawn_window_s=60))
    statuses = []
    for _ in range(5):
        statuses += clock.yawn()
        clock.wait(31)  # at most two yawns ever fall inside a 60 s window
    assert FREQUENT_YAWNING not in events(statuses)
    assert statuses[-1].yawn_count == 5
    assert statuses[-1].recent_yawns == 2


def test_frequent_yawning_alert_is_held_then_clears():
    clock = Clock(make_monitor(yawn_limit=2, yawn_alert_hold_s=2.0))
    clock.yawn()
    clock.yawn()
    assert clock.feed(OPEN_EAR, CLOSED_MAR)[0].frequent_yawning

    clock.wait(1.0)
    assert clock.feed(OPEN_EAR, CLOSED_MAR)[0].frequent_yawning

    clock.wait(1.5)
    status = clock.feed(OPEN_EAR, CLOSED_MAR)[0]
    assert not status.frequent_yawning
    assert not status.alarm


def test_window_restarts_after_frequent_yawning_alert():
    clock = Clock(make_monitor(yawn_limit=2, yawn_alert_hold_s=1.0))
    first = clock.yawn() + clock.yawn()
    assert events(first).count(FREQUENT_YAWNING) == 1
    clock.wait(5)

    one_more = clock.yawn() + clock.feed(OPEN_EAR, CLOSED_MAR)
    assert FREQUENT_YAWNING not in events(one_more)
    assert one_more[-1].recent_yawns == 1
    assert FREQUENT_YAWNING in events(clock.yawn())


# --- no face / reset ------------------------------------------------------

def test_lost_face_resets_runs():
    clock = Clock(make_monitor())
    clock.feed(CLOSED_EAR, YAWN_MAR, 3)
    status = clock.feed(None, None)[0]
    assert not status.face_detected
    assert status.label == "NO FACE"
    assert status.eyes_closed_frames == 0
    assert status.mouth_open_frames == 0
    assert status.ear is None and status.mar is None


def test_lost_face_ends_drowsy_alert():
    clock = Clock(make_monitor())
    clock.feed(CLOSED_EAR, CLOSED_MAR, 10)
    status = clock.feed(None, None)[0]
    assert not status.drowsy
    assert status.events == (DROWSY_END,)


def test_reset_clears_counters_and_history():
    monitor = make_monitor(yawn_limit=5)
    clock = Clock(monitor)
    clock.yawn()
    clock.yawn()
    clock.feed(CLOSED_EAR, CLOSED_MAR, 10)

    monitor.reset()
    status = clock.feed(OPEN_EAR, CLOSED_MAR)[0]
    assert monitor.yawn_count == 0
    assert status.yawn_count == 0
    assert status.recent_yawns == 0
    assert not status.drowsy
    assert status.events == ()


def test_default_timestamp_uses_monotonic_clock():
    status = make_monitor().update(OPEN_EAR, CLOSED_MAR)
    assert status.face_detected
    assert not status.alarm


@pytest.mark.parametrize(
    "overrides",
    [
        {"ear_threshold": 0},
        {"mar_threshold": -1},
        {"ear_consec_frames": 0},
        {"mar_consec_frames": 0},
        {"yawn_limit": 0},
        {"yawn_window_s": 0},
        {"yawn_alert_hold_s": -1},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        MonitorConfig(**overrides)
