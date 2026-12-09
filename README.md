# Driver Drowsiness Detection

A real-time computer-vision system that watches a driver through a webcam and
sounds an alarm when they show signs of fatigue. It tracks 68 facial landmarks
with dlib, computes the **Eye Aspect Ratio (EAR)** and **Mouth Aspect Ratio
(MAR)** on every frame, and raises an alert on prolonged eye closure or
frequent yawning.

Built with Python, OpenCV, dlib and numpy.

## How it works

```
frame -> grayscale -> dlib HOG face detector -> 68-point shape predictor
      -> EAR (both eyes), MAR (inner lips) -> state machine -> overlay + alarm
```

### Eye Aspect Ratio

For each eye, dlib returns six points `p1..p6` (`p1`, `p4` are the corners,
`p2`, `p3` the upper lid, `p6`, `p5` the lower lid):

```
EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
```

EAR stays roughly constant while the eye is open and falls towards zero as it
closes. Because it is a ratio, it does not depend on face size or distance from
the camera. The value used is the mean of both eyes. The metric comes from
T. Soukupová and J. Čech, *Real-Time Eye Blink Detection using Facial
Landmarks*, 21st Computer Vision Winter Workshop (CVWW), 2016.

### Mouth Aspect Ratio

MAR uses the eight inner-lip landmarks (points 60-67), where `q0` and `q4` are
the mouth corners:

```
MAR = (|q1 - q7| + |q2 - q6| + |q3 - q5|) / (3 * |q0 - q4|)
```

The mean mouth opening is divided by mouth width. The inner contour is used
because it gives roughly 0 for a closed mouth, whatever the lip thickness.

### Alert logic

`DrowsinessMonitor` (in `monitor.py`) is a small state machine that gets one
`(EAR, MAR)` pair per frame:

| Condition | Rule | Alarm |
|---|---|---|
| Drowsy | EAR < `--ear-threshold` for `--ear-frames` consecutive frames | Yes, until the eyes reopen |
| Yawn | MAR > `--mar-threshold` for `--mar-frames` consecutive frames; one yawn per mouth opening | No (on-screen notice only) |
| Frequent yawning | `--yawn-limit` yawns within `--yawn-window` seconds | Yes, for 3 s, then the yawn window starts over |

Requiring consecutive frames means ordinary blinks (about 100-400 ms) and
talking do not trigger alerts. If no face is found, the running counters reset.

## Features

- Real-time processing of a webcam or a video file (`--source`)
- Overlay with EAR/MAR values, thresholds, yawn count, status, eye and mouth
  contours, an alert banner and FPS
- Alarm tone generated with numpy and played on a background thread, so the
  video loop never blocks. It uses pygame if available, then simpleaudio, then
  the terminal bell. `--no-sound` gives visual-only alerts
- Optional calibration: measures your open-eye EAR for a few seconds and sets
  the threshold to a fraction of it
- Optional CSV log of alert events (`--log-file`)
- All thresholds configurable from the command line

## Setup

Requires Python 3.10+. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Installing dlib

`pip install dlib` compiles dlib from source, which needs CMake and a C++
compiler.

- **Windows:** either install [CMake](https://cmake.org/download/) and
  Visual Studio Build Tools with the "Desktop development with C++" workload,
  then `pip install dlib`, or skip the build and use the prebuilt wheel:

  ```bash
  pip install dlib-bin
  pip install numpy opencv-python pygame
  ```

- **macOS:** `brew install cmake`, then `pip install dlib`.
- **Linux:** install `cmake` and `build-essential` (Debian/Ubuntu), then
  `pip install dlib`.

### Landmark model

The 68-point model is not included in this repository. Download
`shape_predictor_68_face_landmarks.dat.bz2` from
<http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2>, extract it
(`bunzip2` or 7-Zip) and place it at:

```
models/shape_predictor_68_face_landmarks.dat
```

Or pass a different location with `--predictor`. If the file is missing, the
program exits with a message saying where to get it.

## Usage

```bash
python -m drowsiness                         # default webcam
python -m drowsiness --source 1              # second camera
python -m drowsiness --source drive.mp4      # video file
python -m drowsiness --calibrate --log-file logs/events.csv
```

After `pip install -e .`, the same is available as the `drowsiness-detect`
command.

Keys while running: `q` or `Esc` quits, `r` resets the counters.

### Options

| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Camera index or path to a video file |
| `--predictor` | `models/shape_predictor_68_face_landmarks.dat` | dlib landmark model |
| `--width` | `640` | Resize frames to this width before processing (smaller is faster) |
| `--ear-threshold` | `0.25` | Eyes count as closed below this EAR |
| `--ear-frames` | `20` | Consecutive closed-eye frames before the drowsiness alarm |
| `--mar-threshold` | `0.60` | Mouth counts as wide open above this MAR |
| `--mar-frames` | `15` | Consecutive open-mouth frames that count as a yawn |
| `--yawn-limit` | `3` | Yawns within the window that trigger an alert |
| `--yawn-window` | `120` | Yawn counting window, in seconds |
| `--calibrate` | off | Measure open-eye EAR at start-up and derive the EAR threshold (overrides `--ear-threshold`) |
| `--calibration-seconds` | `5` | Calibration duration |
| `--calibration-fraction` | `0.75` | Threshold = fraction x median open-eye EAR |
| `--log-file` | none | Append alert events to a CSV file |
| `--no-sound` | off | Visual alerts only |

Frame-based settings depend on the frame rate. At 20 FPS, `--ear-frames 20`
means about one second of closed eyes. Check the FPS counter on the overlay
and adjust.

The event log has one row per event (`drowsy_start`, `drowsy_end`, `yawn`,
`frequent_yawning`):

```
timestamp,event,ear,mar,yawn_count
2025-03-01T22:15:04.512,drowsy_start,0.1832,0.0710,0
```

## Project structure

```
driver-drowsiness-detection/
├── src/drowsiness/
│   ├── __main__.py      # python -m drowsiness
│   ├── app.py           # capture loop, wiring, calibration UI
│   ├── cli.py           # argparse options
│   ├── geometry.py      # EAR / MAR and landmark index slices (numpy only)
│   ├── monitor.py       # DrowsinessMonitor state machine (numpy only)
│   ├── calibration.py   # threshold from open-eye EAR samples
│   ├── detector.py      # dlib face detector + landmark predictor
│   ├── overlay.py       # OpenCV drawing
│   ├── alarm.py         # tone generation, background playback, audio backends
│   └── event_log.py     # CSV event logging
├── tests/               # pytest suite (no webcam, OpenCV or dlib needed)
├── models/              # put shape_predictor_68_face_landmarks.dat here
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

The geometry, state machine, calibration and CLI code do not import OpenCV or
dlib, so they can be tested on their own. Only `detector.py`, `overlay.py`
and `app.py` need the computer-vision libraries.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the EAR/MAR formulas (known point sets, plus scale, rotation
and translation invariance), the state machine (alert timing, blinks, yawn
counting, the sliding window, alert hold, lost face, reset), CLI parsing and
validation, calibration, the CSV logger, and the alarm thread with a fake audio
backend. One test checks that importing the app does not import OpenCV or dlib.

## Limitations

- **Lighting:** dlib's HOG detector needs a reasonably lit, front-facing face.
  It degrades in low light and fails in the dark; a production system would
  use an IR camera.
- **Glasses:** reflections and thick frames can disturb the eye landmarks.
  Sunglasses make EAR meaningless.
- **Head pose:** EAR and MAR are 2D ratios. Turning or tilting the head
  distorts them, and a driver whose head drops forward may not be detected at
  all; losing the face resets the counters instead of raising an alarm.
- **Thresholds vary by person:** open-eye EAR depends on eye shape and camera
  angle. Use `--calibrate` or tune `--ear-threshold`.
- **Frame rate:** alert timing is counted in frames, so it changes with
  processing speed.
- **Not a safety device:** this is a personal project and has not been
  validated for real driving.
- The pretrained dlib 68-point model is trained on the iBUG 300-W dataset,
  whose license excludes commercial use.

## License

[MIT](LICENSE)
