# Dab Tracking — Real-Time "HUSS" Hand & Pose Tracker

A real-time computer-vision meme application built with **Python**, **OpenCV**, **MediaPipe (Hands + Pose)**, **NumPy**, and **pygame**.

---

## Features

- **Mirrored Live Webcam Window (`Dab Tracking`)**: Captures webcam feed at `960x540` with smooth 30+ FPS rendering and an on-screen FPS counter.
- **2-Hand Tracking & Handedness Labels**: Detects up to 2 hands (`min_detection_confidence=0.7`, `min_tracking_confidence=0.6`), drawing bounding boxes labelled `"Left Hand"` / `"Right Hand"` with full 21-landmark skeletons.
- **Velocity-Based `"HUSS"` Popups**: Tracks wrist displacement over a sliding window with per-hand cooldowns to spawn scale-up, upward-floating, fading `"HUSS"` popups in randomized bright colors with black outlines.
- **Dab Gesture Detector**: Detects when an arm crosses in front of the face near nose height with a bent elbow (`<= 120°`), flashing a pulsing `"HUSS HUSS HUSS"` banner and playing 3 rapid sound hits.
- **Non-Blocking Audio Engine**: Loops background audio (`huss_music.wav`, toggle with `M`) and triggers `"HUSS"` SFX (`huss.mp3`, with a pure-NumPy filtered-noise + formant synthesizer fallback if no audio file is present).

---

## How to Run

```bash
pip install -r requirements.txt
python huss_tracker.py
```

*(If using the included virtual environment on macOS: `.venv/bin/python huss_tracker.py`)*

- **macOS Camera Permission**: On first run, allow Camera access for Terminal / your IDE under **System Settings -> Privacy & Security -> Camera**.
- **Controls**:
  - **`M`** — Mute / unmute background music
  - **`Q`** or **`Esc`** — Quit cleanly and release the camera

---

## Resume Bullet Point

- **Real-Time Computer Vision Hand & Gesture Tracker (`Python`, `OpenCV`, `MediaPipe`, `NumPy`, `pygame`)** — Built a 30+ FPS dual-hand and upper-body pose tracking desktop application featuring velocity-based wrist-flick detection, geometric elbow-angle dab classification, ROI alpha-blended text animations, and non-blocking multi-channel audio playback.
