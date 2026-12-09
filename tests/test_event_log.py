import csv
from datetime import datetime

from drowsiness.event_log import FIELDS, EventLogger
from drowsiness.monitor import DROWSY_START, YAWN, FrameStatus


def make_status(events=(), ear=0.18, mar=0.7):
    return FrameStatus(
        face_detected=ear is not None,
        ear=ear,
        mar=mar,
        eyes_closed_frames=0,
        mouth_open_frames=0,
        drowsy=DROWSY_START in events,
        yawning=YAWN in events,
        frequent_yawning=False,
        yawn_count=2,
        recent_yawns=1,
        events=tuple(events),
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_writes_header_and_one_row_per_event(tmp_path):
    path = tmp_path / "logs" / "events.csv"
    when = datetime(2025, 3, 1, 22, 15, 0)
    with EventLogger(path) as logger:
        assert logger.log(make_status()) == 0
        assert logger.log(make_status((DROWSY_START, YAWN)), when=when) == 2

    rows = read_rows(path)
    assert rows[0] == list(FIELDS)
    assert rows[1] == ["2025-03-01T22:15:00.000", "drowsy_start", "0.1800", "0.7000", "2"]
    assert rows[2][1] == "yawn"
    assert len(rows) == 3


def test_appends_without_repeating_header(tmp_path):
    path = tmp_path / "events.csv"
    for _ in range(2):
        with EventLogger(path) as logger:
            logger.log(make_status((YAWN,)))
    rows = read_rows(path)
    assert rows.count(list(FIELDS)) == 1
    assert len(rows) == 3


def test_missing_values_written_as_empty(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as logger:
        logger.log(make_status(("drowsy_end",), ear=None, mar=None))
    assert read_rows(path)[1][2:4] == ["", ""]
