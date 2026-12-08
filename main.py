"""Main entry point for the real-time Huss-Huss & Interactive 3D Hologram CV app."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time

import cv2
import numpy as np

import config
from src.audio_engine import PolyphonicAudioEngine
from src.gesture_3d import Holo3DStateController
from src.gesture_huss import HussGestureDetector
from src.holo_renderer import Holo3DRenderer
from src.hud_overlay import draw_hand_skeletons, draw_status_hud
from src.subtitle_fx import SubtitleFXRenderer
from src.tracker import MediaPipeTracker


def ensure_assets_ready() -> None:
    missing = [
        p
        for p in (config.HAND_MODEL_PATH, config.POSE_MODEL_PATH, config.SFX_WAV_PATH)
        if not p.exists()
    ]
    if missing:
        print("[main] Missing required assets/models; running setup_assets.py ...")
        setup_script = config.BASE_DIR / "scripts" / "setup_assets.py"
        subprocess.run([sys.executable, str(setup_script)], check=True)


def _get_screen_resolution() -> tuple[int, int]:
    """Enable Windows DPI awareness and return physical display resolution."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        w = int(ctypes.windll.user32.GetSystemMetrics(0))
        h = int(ctypes.windll.user32.GetSystemMetrics(1))
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return config.FRAME_WIDTH, config.FRAME_HEIGHT


def open_webcam(index: int, target_w: int, target_h: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {index}.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
    return cap


def _fit_frame_to_screen(frame: np.ndarray, screen_w: int, screen_h: int) -> np.ndarray:
    fh, fw = frame.shape[:2]
    if fw == screen_w and fh == screen_h:
        return frame
    scale = min(screen_w / float(fw), screen_h / float(fh))
    new_w = max(1, int(round(fw * scale)))
    new_h = max(1, int(round(fh * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if new_w == screen_w and new_h == screen_h:
        return resized
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    x0 = (screen_w - new_w) // 2
    y0 = (screen_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def main() -> None:
    ensure_assets_ready()

    screen_w, screen_h = _get_screen_resolution()
    cap = open_webcam(config.CAMERA_INDEX, screen_w, screen_h)
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[main] Webcam native: {cam_w}x{cam_h} | Display: {screen_w}x{screen_h}")

    tracker = MediaPipeTracker()
    audio = PolyphonicAudioEngine()
    huss_detector = HussGestureDetector()
    subtitle_fx = SubtitleFXRenderer()
    holo_controller = Holo3DStateController()
    holo_renderer = Holo3DRenderer()

    show_skeleton = True
    show_debug = False
    is_fullscreen = True
    prev_t = time.perf_counter()
    fps = 0.0

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.moveWindow(config.WINDOW_NAME, 0, 0)
    cv2.resizeWindow(config.WINDOW_NAME, screen_w, screen_h)
    cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            inst_fps = 1.0 / dt
            fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            frame = cv2.flip(raw_frame, 1)
            fh, fw = frame.shape[:2]

            tracking = tracker.process(frame, now)

            # 1. Cross-body "Huss" detection -> SFX + kinetic subtitle
            huss_events = huss_detector.update(tracking)
            for evt in huss_events:
                audio.play()
                subtitle_fx.trigger(
                    now,
                    direction=evt.direction,
                    start_px=evt.start_px,
                    end_px=evt.end_px,
                    frame_shape=(fh, fw),
                )

            # 2. Gradient Rectangle & Purple 3D Sphere smooth morph controller
            holo_state = holo_controller.update(
                tracking, now, dt, huss_detector.last_trigger_time
            )

            # 3. Composite visual layers
            frame = holo_renderer.render(frame, holo_state)
            if show_skeleton:
                frame = draw_hand_skeletons(frame, tracking, holo_state)
            frame = subtitle_fx.render(frame, now)
            frame = draw_status_hud(
                frame,
                tracking,
                holo_state,
                huss_detector,
                fps=fps,
                muted=audio.muted,
                show_debug=show_debug,
            )

            display_frame = (
                _fit_frame_to_screen(frame, screen_w, screen_h) if is_fullscreen else frame
            )
            cv2.imshow(config.WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("h"), ord("H")):
                show_skeleton = not show_skeleton
            elif key in (ord("d"), ord("D")):
                show_debug = not show_debug
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                if is_fullscreen:
                    cv2.setWindowProperty(
                        config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                    )
                else:
                    cv2.setWindowProperty(
                        config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL
                    )
                    cv2.resizeWindow(config.WINDOW_NAME, cam_w, cam_h)
            elif key in (ord("m"), ord("M")):
                audio.toggle_mute()
            elif key == ord(" "):
                audio.play()
                subtitle_fx.trigger(now, direction="right_to_left", frame_shape=(fh, fw))
    finally:
        cap.release()
        tracker.close()
        audio.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
