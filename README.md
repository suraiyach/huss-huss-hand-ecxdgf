# Dab Tracking — Real-Time "HUSS" Hand & Pose Tracker

A real-time computer-vision meme application that tracks up to two hands and upper-body pose landmarks to trigger animated **"HUSS"** popups, a **"HUSS HUSS HUSS"** dab detector, and synchronized audio effects.

Includes both:
1. **Desktop App (Python)** — `huss_tracker.py` using OpenCV, MediaPipe Hands + Pose, NumPy audio synthesis, and `pygame.mixer`.
2. **Live Web Demo (Browser / GitHub Pages)** — `docs/index.html` using MediaPipe JS, HTML5 Canvas, and the Web Audio API so anyone can try it directly in their browser with zero installation (100% client-side; no webcam video leaves the user's device).

---

## Features

- **2-Hand Tracking & Handedness Labels**: Detects up to 2 hands in a mirrored feed with bounding boxes, `"Left Hand"` / `"Right Hand"` labels, and full 21-point hand skeletons.
- **Velocity-Based `"HUSS"` Popups**: Tracks wrist displacement over a sliding time/frame window with per-hand cooldowns to spawn scale-in, upward-floating, fading meme text with randomized bright colors and black outlines.
- **Dab Gesture Detector**: Computes shoulder-normalized wrist-to-nose alignment and interior elbow joint angles (`<= 120°`) to detect a dab pose, triggering a pulsing `"HUSS HUSS HUSS"` banner and rapid triple-hit audio.
- **Non-Blocking Audio Engine**: Plays looping background meme audio (`M` to mute/unmute) plus layered `"HUSS"` SFX with a pure-NumPy filtered-noise + formant synthesizer fallback when no audio file is supplied.

---

## Run Locally (Python Desktop App)

```bash
pip install -r requirements.txt
python huss_tracker.py
```

- **macOS Camera Permission**: Grant camera access to Terminal / your IDE under **System Settings -> Privacy & Security -> Camera**.
- **Controls**: Press **`M`** to toggle background music, **`Q`** or **`Esc`** to quit cleanly.

---

## Run Locally (Web Version on `localhost`)

Because browsers require `http://localhost` or `https://` for webcam access (`getUserMedia`), serve the `docs/` folder over HTTP:

```bash
python3 -m http.server 8000 --directory docs
```

Then open **http://localhost:8000** in Chrome, Safari, or Edge and click **Start Camera**.

---

## Publish Free Online (GitHub Pages) for Your Resume

1. Push this repository to GitHub (`git init`, `git add .`, `git commit -m "Add HUSS hand tracker and web demo"`, push to `main`).
2. On GitHub, open **Settings -> Pages**.
3. Under **Build and deployment -> Source**, select **Deploy from a branch**.
4. Choose branch **`main`** and folder **`/docs`**, then click **Save**.
5. Within ~1 minute, your live public URL (`https://<your-username>.github.io/<repo-name>/`) will be ready to put on your resume and LinkedIn.

---

## Resume Bullet Points (Copy & Customize)

- **Real-Time Computer Vision Hand & Gesture Tracker (`Python`, `OpenCV`, `MediaPipe`, `JavaScript`, `Web Audio API`)** — Built a 30+ FPS dual-hand and upper-body pose tracking app featuring velocity-based wrist-flick detection, geometric elbow-angle dab classification, ROI alpha-blended text animations, and non-blocking audio playback; shipped both a Python desktop client and a zero-backend browser demo on GitHub Pages.
