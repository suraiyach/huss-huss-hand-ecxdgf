"""
HUSS Hand Tracker & Dab Detector
Real-time webcam meme app built with OpenCV, MediaPipe Hands + Pose, and pygame.
"""

import argparse
from collections import deque
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pygame


# ==============================================================================
# Tunable Constants
# ==============================================================================

WINDOW_TITLE = "Dab Tracking"
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
MIRROR_FEED = True
AUTO_LOW_LIGHT_BOOST = True
LOW_LIGHT_MEAN_THRESHOLD = 50.0

# MediaPipe confidence thresholds
HAND_MIN_DETECTION_CONFIDENCE = 0.7
HAND_MIN_TRACKING_CONFIDENCE = 0.6
POSE_MIN_DETECTION_CONFIDENCE = 0.6
POSE_MIN_TRACKING_CONFIDENCE = 0.6

# Bounding box & landmark styling
BBOX_PADDING_PX = 18
BBOX_COLOR = (0, 255, 180)  # BGR
BBOX_THICKNESS = 2

# Quick-movement "HUSS" trigger settings
MOVEMENT_WINDOW_FRAMES = 5       # Lookback window in frames for wrist displacement
MOVEMENT_MAX_AGE_SEC = 0.25      # Ignore stale wrist samples older than this
MOVEMENT_THRESHOLD_PX = 90.0     # Wrist travel distance (px) to trigger HUSS
HUSS_COOLDOWN_SEC = 0.35         # Per-hand cooldown between HUSS spawns

# "HUSS" popup animation settings
HUSS_FADE_TIME_SEC = 0.8         # Total popup lifetime (~0.8s)
HUSS_FLOAT_PX = 65               # Upward float distance over popup lifetime
HUSS_BASE_FONT_SCALE = 1.6       # Base OpenCV font scale for "HUSS"
HUSS_FONT_THICKNESS = 4          # Stroke thickness for colored fill

# Dab detector ("HUSS HUSS HUSS") settings
DAB_NOSE_HEIGHT_RATIO = 0.55     # Max |wrist.y - nose.y| / shoulder_width
DAB_NOSE_CROSS_RATIO = 0.70      # Max |wrist.x - nose.x| / shoulder_width
DAB_MAX_ELBOW_ANGLE_DEG = 120.0  # Elbow must be bent below this angle
DAB_MIN_VISIBILITY = 0.5         # Minimum MediaPipe Pose landmark visibility
DAB_COOLDOWN_SEC = 1.8           # Cooldown between dab triggers
DAB_BANNER_DURATION_SEC = 1.4    # How long "HUSS HUSS HUSS" stays on screen
DAB_FONT_SCALE = 2.0             # Base font scale for "HUSS HUSS HUSS"

# Sound synthesis & playback settings
AUDIO_SAMPLE_RATE = 44100
AUDIO_DURATION_SEC = 0.26
SOUND_VOLUME = 1.0               # Output volume (0.0 to 1.0)
SOUND_COOLDOWN_SEC = 0.35        # Minimum gap between normal HUSS sound triggers
DAB_SOUND_INTERVAL_SEC = 0.22    # Spacing between the 3 rapid dab sounds
CUSTOM_SOUND_FILE: Optional[str] = "huss.mp3"  # Loaded if present; else NumPy synth fallback
BACKGROUND_MUSIC_FILE: Optional[str] = "huss_music.wav"  # Looping background meme track
MUSIC_VOLUME = 0.55              # Background music volume (0.0 to 1.0)

# Bright meme colors in BGR format
MEME_COLORS_BGR: List[Tuple[int, int, int]] = [
    (0, 255, 255),   # Bright Yellow
    (255, 255, 0),   # Electric Cyan
    (180, 50, 255),  # Hot Pink
    (50, 255, 100),  # Neon Lime
    (0, 140, 255),   # Vivid Orange
    (255, 90, 220),  # Magenta
    (90, 255, 210),  # Mint
]


# ==============================================================================
# Sound Synthesis (Pure NumPy, no external audio files)
# ==============================================================================

def resolve_asset_path(asset_file: str) -> Path:
    """Resolve relative asset filenames next to this script."""
    path = Path(asset_file)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def start_background_music() -> bool:
    """Start looping BACKGROUND_MUSIC_FILE via pygame.mixer.music if available."""
    if not BACKGROUND_MUSIC_FILE or not pygame.mixer.get_init():
        return False
    music_path = resolve_asset_path(BACKGROUND_MUSIC_FILE)
    if not music_path.is_file():
        return False
    try:
        pygame.mixer.music.load(str(music_path))
        pygame.mixer.music.set_volume(MUSIC_VOLUME)
        pygame.mixer.music.play(-1)
        return True
    except pygame.error as exc:
        print(f"[Audio] Warning: could not play background music '{music_path}' ({exc}).")
        return False


def create_huss_sound() -> Optional[pygame.mixer.Sound]:
    """Load CUSTOM_SOUND_FILE if provided, else synthesize a punchy 'HUSS' effect via numpy."""
    try:
        pygame.mixer.init(frequency=AUDIO_SAMPLE_RATE, size=-16, channels=2, buffer=512)
    except pygame.error as exc:
        print(f"[Audio] Warning: could not initialize pygame.mixer ({exc}). Continuing muted.")
        return None

    if CUSTOM_SOUND_FILE:
        sound_path = resolve_asset_path(CUSTOM_SOUND_FILE)
        if sound_path.is_file():
            try:
                sound = pygame.mixer.Sound(str(sound_path))
                sound.set_volume(SOUND_VOLUME)
                return sound
            except pygame.error as exc:
                print(f"[Audio] Warning: failed to load '{sound_path}' ({exc}); using synth.")

    num_samples = int(AUDIO_SAMPLE_RATE * AUDIO_DURATION_SEC)
    t = np.linspace(0.0, AUDIO_DURATION_SEC, num_samples, endpoint=False)

    rng = np.random.default_rng()
    noise = rng.standard_normal(num_samples)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / AUDIO_SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)

    # 'H' aspiration burst (500–3500 Hz)
    h_band = np.exp(-0.5 * ((freqs - 2200.0) / 900.0) ** 2)
    h_band[freqs < 500.0] = 0.0
    h_noise = np.fft.irfft(spectrum * h_band, n=num_samples)
    h_noise /= max(np.max(np.abs(h_noise)), 1e-6)

    # 'SS' sharp sibilant tail (2800–7500 Hz)
    s_band = np.exp(-0.5 * ((freqs - 5600.0) / 1400.0) ** 2)
    s_band[freqs < 2800.0] = 0.0
    s_noise = np.fft.irfft(spectrum * s_band, n=num_samples)
    s_noise /= max(np.max(np.abs(s_noise)), 1e-6)

    # 'UH' punchy formant pulse (vocal-like chesty impact)
    f0 = 155.0 - 25.0 * (t / AUDIO_DURATION_SEC)
    phase = 2.0 * np.pi * np.cumsum(f0) / AUDIO_SAMPLE_RATE
    glottal = np.tanh(2.5 * np.sin(phase)) + 0.5 * np.sin(4.0 * phase) + 0.3 * np.sin(7.0 * phase)
    uh_spec = np.fft.rfft(glottal)
    uh_formant = (
        np.exp(-0.5 * ((freqs - 620.0) / 160.0) ** 2)
        + 0.65 * np.exp(-0.5 * ((freqs - 1180.0) / 220.0) ** 2)
    )
    uh_tone = np.fft.irfft(uh_spec * uh_formant, n=num_samples)
    uh_tone /= max(np.max(np.abs(uh_tone)), 1e-6)

    # Sequential H -> UH -> SS envelopes across 0.26s
    env_h = np.exp(-((t - 0.025) / 0.022) ** 2)
    env_uh = np.exp(-((t - 0.075) / 0.035) ** 2)
    env_s = np.exp(-((t - 0.145) / 0.055) ** 2) * (t >= 0.08)

    mono = 0.55 * h_noise * env_h + 0.85 * uh_tone * env_uh + 0.70 * s_noise * env_s
    fade = max(1, int(0.008 * AUDIO_SAMPLE_RATE))
    mono[:fade] *= np.linspace(0.0, 1.0, fade)
    mono[-fade:] *= np.linspace(1.0, 0.0, fade)
    mono = mono / max(np.max(np.abs(mono)), 1e-6) * 0.92

    pcm16 = (mono * 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm16, pcm16)).copy(order="C")
    sound = pygame.sndarray.make_sound(stereo)
    sound.set_volume(SOUND_VOLUME)
    return sound


# ==============================================================================
# Drawing & Geometry Helpers
# ==============================================================================

def draw_outlined_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
) -> None:
    """Draw bold text with a black outline so it stays readable on any background."""
    outline_thickness = thickness + max(4, int(round(font_scale * 3)))
    cv2.putText(img, text, org, font, font_scale, (0, 0, 0), outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, font, font_scale, color, thickness, cv2.LINE_AA)


def draw_fading_popup(
    frame: np.ndarray,
    text: str,
    center_x: int,
    center_y: int,
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int,
    alpha: float,
) -> None:
    """Alpha-blend an outlined text popup using only a tight ROI around the text."""
    if alpha <= 0.01:
        return

    font = cv2.FONT_HERSHEY_DUPLEX
    outline_thickness = thickness + max(4, int(round(font_scale * 3)))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, outline_thickness)

    pad = outline_thickness + 6
    text_x = center_x - tw // 2
    text_y = center_y + th // 2

    h, w = frame.shape[:2]
    x1 = max(0, text_x - pad)
    y1 = max(0, text_y - th - pad)
    x2 = min(w, text_x + tw + pad)
    y2 = min(h, text_y + baseline + pad)
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    local_org = (text_x - x1, text_y - y1)
    draw_outlined_text(overlay, text, local_org, font_scale, color, thickness, font=font)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def compute_angle_deg(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
) -> float:
    """Return the interior angle ABC in degrees (vertex at b)."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    mag_ba = math.hypot(*ba)
    mag_bc = math.hypot(*bc)
    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 180.0
    cos_angle = (ba[0] * bc[0] + ba[1] * bc[1]) / (mag_ba * mag_bc)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    return math.degrees(math.acos(cos_angle))


def is_arm_dabbing(
    nose,
    own_shoulder,
    elbow,
    wrist,
    shoulder_width: float,
) -> bool:
    """Check if one arm is crossed in front of the face with a bent elbow."""
    if min(
        nose.visibility,
        own_shoulder.visibility,
        elbow.visibility,
        wrist.visibility,
    ) < DAB_MIN_VISIBILITY:
        return False

    # 1. Wrist near nose landmark height
    if abs(wrist.y - nose.y) > DAB_NOSE_HEIGHT_RATIO * shoulder_width:
        return False

    # 2. Wrist horizontally near the nose and crossing in front of the face
    #    (closer to nose/opposite side than the elbow is)
    wrist_to_nose_x = abs(wrist.x - nose.x)
    elbow_to_nose_x = abs(elbow.x - nose.x)
    if wrist_to_nose_x > DAB_NOSE_CROSS_RATIO * shoulder_width:
        return False
    if wrist_to_nose_x >= elbow_to_nose_x:
        return False

    # 3. Elbow bent
    elbow_angle = compute_angle_deg(
        (own_shoulder.x, own_shoulder.y),
        (elbow.x, elbow.y),
        (wrist.x, wrist.y),
    )
    return elbow_angle <= DAB_MAX_ELBOW_ANGLE_DEG


def detect_dab(pose_landmarks) -> bool:
    """Return True if either arm is performing a dab pose."""
    if pose_landmarks is None:
        return False

    lm = pose_landmarks.landmark
    pl = mp.solutions.pose.PoseLandmark

    nose = lm[pl.NOSE]
    l_sh = lm[pl.LEFT_SHOULDER]
    r_sh = lm[pl.RIGHT_SHOULDER]
    if min(l_sh.visibility, r_sh.visibility) < DAB_MIN_VISIBILITY:
        return False

    shoulder_width = math.hypot(l_sh.x - r_sh.x, l_sh.y - r_sh.y)
    if shoulder_width < 0.05:
        return False

    left_dab = is_arm_dabbing(
        nose, l_sh, lm[pl.LEFT_ELBOW], lm[pl.LEFT_WRIST], shoulder_width
    )
    right_dab = is_arm_dabbing(
        nose, r_sh, lm[pl.RIGHT_ELBOW], lm[pl.RIGHT_WRIST], shoulder_width
    )
    return left_dab or right_dab


# ==============================================================================
# Main Application Loop
# ==============================================================================

def configure_capture(cap: cv2.VideoCapture) -> None:
    """Apply target resolution and FPS to an open VideoCapture."""
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)


def open_camera(camera_index: int) -> Tuple[Optional[cv2.VideoCapture], int]:
    """Open webcam at camera_index, giving macOS time to complete its permission dialog."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        # On macOS, the first cv2.VideoCapture() call triggers an async permission
        # prompt ("status 0, requesting...") and returns immediately before the user
        # can click Allow. Keep the event loop alive and retry briefly.
        print(
            "[Camera] Waiting for camera access...\n"
            "If macOS asks for Camera permission, click 'Allow'."
        )
        for _ in range(5):
            for _ in range(20):
                cv2.waitKey(100)
            cap = cv2.VideoCapture(camera_index)
            if cap.isOpened():
                break
            cap.release()

    if not cap.isOpened():
        print(
            f"\n[Camera] Error: could not open webcam (index {camera_index}).\n"
            "On macOS, grant Camera access to your Terminal / IDE under:\n"
            "  System Settings -> Privacy & Security -> Camera\n"
            "(Make sure 'Terminal' is toggled ON, then restart Terminal if needed.)"
        )
        while True:
            try:
                choice = input(
                    "Press Enter to retry after enabling Camera access (or 'q' + Enter to quit): "
                )
            except (EOFError, KeyboardInterrupt):
                return None, camera_index
            if choice.strip().lower() == "q":
                return None, camera_index
            cap = cv2.VideoCapture(camera_index)
            if cap.isOpened():
                break
            cap.release()
            print("[Camera] Still unable to open camera. Please check Privacy & Security -> Camera.")

    configure_capture(cap)
    return cap, camera_index


def switch_to_camera(
    current_cap: cv2.VideoCapture, current_index: int, target_index: int
) -> Tuple[cv2.VideoCapture, int]:
    """Switch capture to target_index if it opens cleanly."""
    if target_index == current_index:
        return current_cap, current_index
    new_cap = cv2.VideoCapture(target_index)
    if new_cap.isOpened():
        configure_capture(new_cap)
        current_cap.release()
        print(f"[Camera] Switched to camera index {target_index}.")
        return new_cap, target_index
    new_cap.release()
    return current_cap, current_index


def cycle_camera(current_cap: cv2.VideoCapture, current_index: int) -> Tuple[cv2.VideoCapture, int]:
    """Try switching to the next available camera index (0 -> 1 -> 2)."""
    for offset in (1, 2):
        next_index = (current_index + offset) % 3
        new_cap, new_index = switch_to_camera(current_cap, current_index, next_index)
        if new_index != current_index:
            return new_cap, new_index
    return current_cap, current_index


def has_visible_face(cap: cv2.VideoCapture, pose) -> bool:
    """Read a few warmup frames and return True if Pose sees a face/nose."""
    pl = mp.solutions.pose.PoseLandmark
    for _ in range(6):
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if res.pose_landmarks and res.pose_landmarks.landmark[pl.NOSE].visibility >= 0.5:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="HUSS Hand Tracker & Dab Detector")
    parser.add_argument("--cam", type=int, default=None, help="Webcam index (e.g. 0 or 1)")
    args = parser.parse_args()

    huss_sound = create_huss_sound()
    music_available = start_background_music()
    music_muted = False

    start_index = CAMERA_INDEX if args.cam is None else args.cam
    cap, active_cam_index = open_camera(start_index)
    if cap is None:
        pygame.mixer.quit()
        return

    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=HAND_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=HAND_MIN_TRACKING_CONFIDENCE,
    )
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        min_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE,
    )

    # If index 0 didn't detect a user in front of it (e.g., iPhone Continuity Camera
    # took index 0), check index 1 and switch automatically if index 1 sees the user.
    if args.cam is None and active_cam_index == 0 and not has_visible_face(cap, pose):
        alt_cap = cv2.VideoCapture(1)
        if alt_cap.isOpened():
            configure_capture(alt_cap)
            if has_visible_face(alt_cap, pose):
                cap.release()
                cap = alt_cap
                active_cam_index = 1
                print("[Camera] Front face detected on camera index 1; switched automatically.")
            else:
                alt_cap.release()

    # State tracking
    wrist_history: Dict[str, deque] = {}
    last_hand_seen: Dict[str, float] = {}
    last_huss_time: Dict[str, float] = {}
    last_sound_time = 0.0
    last_dab_time = 0.0
    dab_banner_until = 0.0
    dab_banner_color = MEME_COLORS_BGR[0]

    # Each popup: dict(x, y, created, color)
    popups: List[dict] = []
    # Non-blocking queue of scheduled timestamps to trigger sound playback
    pending_sound_times: List[float] = []

    fps_smoothed = 0.0
    prev_time = time.perf_counter()
    # Precompute fast gamma LUT (~0.55) to lift dim evening webcam feeds for hand detection
    low_light_lut = np.array(
        [min(255, int(round(((i / 255.0) ** 0.55) * 255.0))) for i in range(256)],
        dtype=np.uint8,
    )

    def trigger_sound(now: float, force: bool = False) -> None:
        nonlocal last_sound_time
        if huss_sound is None:
            return
        if force or (now - last_sound_time >= SOUND_COOLDOWN_SEC):
            huss_sound.play()
            last_sound_time = now

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                # Skip empty frames gracefully without crashing
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                continue

            # Resize if camera ignored requested dimensions to keep 30 FPS smooth
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            if MIRROR_FEED:
                frame = cv2.flip(frame, 1)

            frame_mean = float(frame[::8, ::8].mean())
            if AUTO_LOW_LIGHT_BOOST and frame_mean < LOW_LIGHT_MEAN_THRESHOLD:
                frame = cv2.LUT(frame, low_light_lut)

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            inst_fps = 1.0 / dt
            fps_smoothed = inst_fps if fps_smoothed == 0.0 else (0.9 * fps_smoothed + 0.1 * inst_fps)

            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            hand_results = hands.process(rgb_frame)
            pose_results = pose.process(rgb_frame)
            rgb_frame.flags.writeable = True

            # ------------------------------------------------------------------
            # 1. Hand Tracking, Bounding Boxes, Labels & Quick-Movement HUSS
            # ------------------------------------------------------------------
            seen_keys = set()
            if hand_results.multi_hand_landmarks:
                handedness_list = hand_results.multi_handedness or []
                for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    raw_label = "Hand"
                    if idx < len(handedness_list) and handedness_list[idx].classification:
                        raw_label = handedness_list[idx].classification[0].label

                    # MediaPipe Hands determines handedness assuming a mirrored (selfie)
                    # input image. When MIRROR_FEED is True, the flipped frame matches
                    # MediaPipe's expectation directly; when False, invert the label.
                    if MIRROR_FEED:
                        display_label = (
                            f"{raw_label} Hand" if raw_label in ("Left", "Right") else raw_label
                        )
                    else:
                        if raw_label == "Left":
                            display_label = "Right Hand"
                        elif raw_label == "Right":
                            display_label = "Left Hand"
                        else:
                            display_label = raw_label

                    # Disambiguate if two hands momentarily share the same label
                    track_key = display_label if display_label not in seen_keys else f"{display_label}_{idx}"
                    seen_keys.add(track_key)

                    # Draw hand landmarks & skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # Compute padded bounding box from all 21 landmarks
                    xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
                    ys = [int(lm.y * h) for lm in hand_landmarks.landmark]
                    x1 = max(0, min(xs) - BBOX_PADDING_PX)
                    y1 = max(0, min(ys) - BBOX_PADDING_PX)
                    x2 = min(w - 1, max(xs) + BBOX_PADDING_PX)
                    y2 = min(h - 1, max(ys) + BBOX_PADDING_PX)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)

                    # Label pill above (or inside top of) bounding box
                    label_font = cv2.FONT_HERSHEY_SIMPLEX
                    (lw, lh), _ = cv2.getTextSize(display_label, label_font, 0.65, 2)
                    pill_y1 = max(0, y1 - lh - 10)
                    pill_y2 = pill_y1 + lh + 10
                    cv2.rectangle(frame, (x1, pill_y1), (x1 + lw + 12, pill_y2), BBOX_COLOR, -1)
                    cv2.putText(
                        frame,
                        display_label,
                        (x1 + 6, pill_y2 - 5),
                        label_font,
                        0.65,
                        (0, 0, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    # Track wrist (landmark 0) displacement for quick-movement HUSS
                    wrist_lm = hand_landmarks.landmark[0]
                    wrist_px = (wrist_lm.x * w, wrist_lm.y * h)

                    # Reset history if this hand was out of view briefly
                    if now - last_hand_seen.get(track_key, 0.0) > MOVEMENT_MAX_AGE_SEC:
                        wrist_history[track_key] = deque(maxlen=MOVEMENT_WINDOW_FRAMES)

                    history = wrist_history.setdefault(
                        track_key, deque(maxlen=MOVEMENT_WINDOW_FRAMES)
                    )
                    history.append((now, wrist_px[0], wrist_px[1]))
                    last_hand_seen[track_key] = now

                    # Purge samples older than MOVEMENT_MAX_AGE_SEC
                    while len(history) > 1 and (now - history[0][0]) > MOVEMENT_MAX_AGE_SEC:
                        history.popleft()

                    if len(history) >= 2:
                        dist = max(
                            math.hypot(wrist_px[0] - old_x, wrist_px[1] - old_y)
                            for _, old_x, old_y in list(history)[:-1]
                        )
                        if (
                            dist >= MOVEMENT_THRESHOLD_PX
                            and (now - last_huss_time.get(track_key, 0.0)) >= HUSS_COOLDOWN_SEC
                        ):
                            last_huss_time[track_key] = now
                            history.clear()
                            popups.append(
                                {
                                    "x": int(max(70, min(w - 70, wrist_px[0]))),
                                    "y": int(max(60, min(h - 40, y1 - 15))),
                                    "created": now,
                                    "color": random.choice(MEME_COLORS_BGR),
                                }
                            )
                            trigger_sound(now)

            # ------------------------------------------------------------------
            # 2. Dab Detector ("HUSS HUSS HUSS" + 3x rapid sound)
            # ------------------------------------------------------------------
            if detect_dab(pose_results.pose_landmarks) and (now - last_dab_time >= DAB_COOLDOWN_SEC):
                last_dab_time = now
                dab_banner_until = now + DAB_BANNER_DURATION_SEC
                dab_banner_color = random.choice(MEME_COLORS_BGR)
                # Schedule 3 rapid sounds without blocking the video loop
                for i in range(3):
                    pending_sound_times.append(now + i * DAB_SOUND_INTERVAL_SEC)

            # Process any scheduled dab sounds due right now
            if pending_sound_times:
                remaining_sounds: List[float] = []
                for scheduled_t in pending_sound_times:
                    if now >= scheduled_t:
                        trigger_sound(now, force=True)
                    else:
                        remaining_sounds.append(scheduled_t)
                pending_sound_times = remaining_sounds

            # ------------------------------------------------------------------
            # 3. Render Floating "HUSS" Popups (scale-up, float, fade out)
            # ------------------------------------------------------------------
            active_popups: List[dict] = []
            for popup in popups:
                elapsed = now - popup["created"]
                if elapsed >= HUSS_FADE_TIME_SEC:
                    continue
                active_popups.append(popup)

                progress = elapsed / HUSS_FADE_TIME_SEC
                # Slight pop-in scale-up during the first 25%, then settle smoothly
                if progress < 0.25:
                    scale_mult = 0.75 + 0.45 * (progress / 0.25)
                else:
                    scale_mult = 1.20 - 0.15 * ((progress - 0.25) / 0.75)

                # Float upward and fade out smoothly
                float_y = int(popup["y"] - HUSS_FLOAT_PX * progress)
                alpha = 1.0 if progress < 0.30 else max(0.0, 1.0 - (progress - 0.30) / 0.70)

                draw_fading_popup(
                    frame=frame,
                    text="HUSS",
                    center_x=popup["x"],
                    center_y=float_y,
                    font_scale=HUSS_BASE_FONT_SCALE * scale_mult,
                    color=popup["color"],
                    thickness=HUSS_FONT_THICKNESS,
                    alpha=alpha,
                )
            popups = active_popups

            # ------------------------------------------------------------------
            # 4. Render "HUSS HUSS HUSS" Dab Banner
            # ------------------------------------------------------------------
            if now < dab_banner_until:
                banner_remaining = dab_banner_until - now
                banner_progress = 1.0 - (banner_remaining / DAB_BANNER_DURATION_SEC)
                pulse = 1.0 + 0.12 * math.sin(banner_progress * math.pi * 6.0)
                banner_alpha = min(1.0, banner_remaining / 0.35)
                draw_fading_popup(
                    frame=frame,
                    text="HUSS HUSS HUSS",
                    center_x=w // 2,
                    center_y=int(h * 0.22),
                    font_scale=DAB_FONT_SCALE * pulse,
                    color=dab_banner_color,
                    thickness=5,
                    alpha=banner_alpha,
                )

            # ------------------------------------------------------------------
            # 5. Render FPS Counter & Quit Hint
            # ------------------------------------------------------------------
            draw_outlined_text(
                frame,
                f"FPS: {fps_smoothed:4.1f}",
                (14, 34),
                font_scale=0.8,
                color=(0, 255, 140),
                thickness=2,
                font=cv2.FONT_HERSHEY_SIMPLEX,
            )
            if frame_mean < 12.0:
                draw_outlined_text(
                    frame,
                    "Camera is dark - uncover lens or press C to switch cam",
                    (14, 70),
                    font_scale=0.6,
                    color=(0, 180, 255),
                    thickness=2,
                    font=cv2.FONT_HERSHEY_SIMPLEX,
                )

            hint_text = f"Q/Esc: Quit  |  C or 0/1: Cam ({active_cam_index})"
            if music_available:
                hint_text += f"  |  M: Music {'OFF' if music_muted else 'ON'}"
            draw_outlined_text(
                frame,
                hint_text,
                (14, h - 16),
                font_scale=0.55,
                color=(230, 230, 230),
                thickness=1,
                font=cv2.FONT_HERSHEY_SIMPLEX,
            )

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")):
                cap, active_cam_index = cycle_camera(cap, active_cam_index)
                wrist_history.clear()
                last_hand_seen.clear()
            elif key in (ord("0"), ord("1"), ord("2")):
                cap, active_cam_index = switch_to_camera(cap, active_cam_index, int(chr(key)))
                wrist_history.clear()
                last_hand_seen.clear()
            if music_available and key in (ord("m"), ord("M")):
                music_muted = not music_muted
                if music_muted:
                    pygame.mixer.music.pause()
                else:
                    pygame.mixer.music.unpause()
    finally:
        hands.close()
        pose.close()
        cap.release()
        cv2.destroyAllWindows()
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
