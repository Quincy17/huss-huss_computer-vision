"""Main entry point for the real-time Huss-Huss, 3D Hologram & Anime Jutsu CV app."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

import config
from src.anime_jutsu import AnimeJutsuController, AnimeJutsuRenderer, JutsuState
from src.audio_engine import PolyphonicAudioEngine
from src.gesture_3d import Holo3DStateController
from src.gesture_huss import HussGestureDetector
from src.holo_renderer import Holo3DRenderer
from src.hud_overlay import draw_hand_skeletons, draw_status_hud
from src.recorder import CleanVideoRecorder
from src.subtitle_fx import SubtitleFXRenderer
from src.tracker import MediaPipeTracker
from src.vfx_particles import ParticleSystem, ScreenShake


def ensure_assets_ready() -> None:
    required = [config.HAND_MODEL_PATH, config.POSE_MODEL_PATH, config.SFX_WAV_PATH]
    if config.DOMAIN_MP3_PATH.exists():
        required.append(config.DOMAIN_WAV_PATH)
    if config.CHIDORI_MP3_PATH.exists():
        required.append(config.CHIDORI_WAV_PATH)
    missing = [p for p in required if not p.exists()]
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


class ThreadedCamera:
    """Continuously grabs webcam frames on a background thread so read() never stalls."""

    def __init__(self, index: int, target_w: int, target_h: int) -> None:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {index}.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
        self._cap = cap

        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._running = True

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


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
    cam = ThreadedCamera(config.CAMERA_INDEX, screen_w, screen_h)
    print(f"[main] Webcam native: {cam.width}x{cam.height} | Display: {screen_w}x{screen_h}")

    tracker = MediaPipeTracker()
    audio = PolyphonicAudioEngine()
    huss_detector = HussGestureDetector()
    subtitle_fx = SubtitleFXRenderer()
    holo_controller = Holo3DStateController()
    holo_renderer = Holo3DRenderer()
    jutsu_controller = AnimeJutsuController()
    jutsu_renderer = AnimeJutsuRenderer()
    particles = ParticleSystem()
    shake = ScreenShake()
    recorder = CleanVideoRecorder()

    show_skeleton = True
    show_debug = False
    is_fullscreen = True
    jutsu_enabled = True
    theme_idx = 0
    prev_t = time.perf_counter()
    fps = 0.0

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.moveWindow(config.WINDOW_NAME, 0, 0)
    cv2.resizeWindow(config.WINDOW_NAME, screen_w, screen_h)
    cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            raw_frame = cam.read()
            if raw_frame is None:
                time.sleep(0.005)
                continue

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            inst_fps = 1.0 / dt
            fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            theme = config.COLOR_THEMES[theme_idx]
            frame = cv2.flip(raw_frame, 1)
            fh, fw = frame.shape[:2]

            tracking = tracker.process(frame, now)

            # 1. Anime Jutsu detection (Hollow Purple, Domain Expansion, Chidori, Finger Gun, Peace)
            hollow_fused_center: Optional[np.ndarray] = None
            if jutsu_enabled:
                jutsu_state = jutsu_controller.update(tracking, now, dt)
                for ev_name, payload in jutsu_state.events:
                    if ev_name == "domain_enter":
                        audio.start_domain()
                        subtitle_fx.trigger_callout(now, "DOMAIN EXPANSION!", (130, 170, 255))
                        shake.trigger(6.5, 0.25)
                    elif ev_name == "domain_exit":
                        audio.stop_domain()
                    elif ev_name == "chidori_enter":
                        audio.start_chidori()
                    elif ev_name == "chidori_exit":
                        audio.stop_chidori()
                    elif ev_name == "hollow_merge":
                        hollow_fused_center = payload["center_px"]
                        audio.play_hollow_purple()
                        subtitle_fx.trigger_callout(now, "HOLLOW PURPLE!", (200, 75, 255))
                        particles.spawn_burst(
                            hollow_fused_center,
                            [(255, 70, 185), (255, 195, 245), (255, 165, 25), (55, 45, 255)],
                            count=115,
                        )
                        particles.spawn_shockwave(
                            hollow_fused_center, max_radius=320.0, color_bgr=(255, 90, 220), duration=0.48
                        )
                        shake.trigger(14.0, 0.35)
                    elif ev_name == "bang_fire":
                        audio.play_bang()
                        subtitle_fx.trigger_callout(now, "BANG!", (255, 195, 40))
                        particles.spawn_bang_shot(
                            payload["origin_px"], payload["dir_vec"], (0, 210, 255)
                        )
                        shake.trigger(9.0, 0.16)
            else:
                jutsu_state = JutsuState()

            # 2. Elastic 3D Gradient Rect & Interactive Sphere State
            holo_state = holo_controller.update(
                tracking,
                now,
                dt,
                huss_detector.last_trigger_time,
                active_theme=theme,
                hollow_charging=(jutsu_state.hollow_phase == "CHARGING"),
                hollow_fused_center_px=hollow_fused_center,
                suppress_holo=jutsu_state.suppress_holo,
                suppress_hand_ids=jutsu_state.suppress_hand_ids,
            )

            # 3. Cross-body "Huss" detection -> Combo Pitch SFX + Shatter Active Object + Subtitle
            huss_events = huss_detector.update(tracking)
            for evt in huss_events:
                streak = subtitle_fx.trigger(
                    now,
                    direction=evt.direction,
                    start_px=evt.start_px,
                    end_px=evt.end_px,
                    frame_shape=(fh, fw),
                )
                pitch = min(1.0 + (streak - 1) * config.HUSS_PITCH_STEP, config.HUSS_PITCH_MAX)
                audio.play(pitch=pitch)

                if holo_state.visible and holo_renderer.last_surface_points_2d is not None:
                    swipe_x = -1.0 if evt.direction == "right_to_left" else 1.0
                    shatter_cols = [theme["rect_left"], theme["rect_right"], theme["sphere_hl"]]
                    particles.spawn_shatter(
                        holo_renderer.last_surface_points_2d, swipe_x, shatter_cols, count=115
                    )
                    audio.play_shatter()
                    shake.trigger(8.5, 0.18)
                    holo_controller.shatter(now)
                    holo_state.visible = False
                    holo_state.visibility = 0.0
                elif streak >= 3:
                    shake.trigger(4.5, 0.10)

            # 4. Dynamic Ambient Energy Hum & Chidori Crackle
            hum_vol = 0.0
            hum_freq = 110.0
            crackle_vol = 0.0
            if holo_state.visible:
                if holo_state.morph_eased < 0.5:
                    hum_vol = 0.032 * holo_state.visibility
                    hum_freq = 92.0 + float(np.clip(holo_state.half_extents[0], 20.0, 260.0)) * 0.35
                else:
                    hum_vol = (0.030 + 0.042 * holo_state.sphere_growth) * holo_state.visibility
                    hum_freq = 118.0 + 135.0 * holo_state.sphere_growth
            elif jutsu_state.hollow_phase == "CHARGING":
                hum_vol = 0.048
                hum_freq = 155.0
            if jutsu_state.chidori_hands:
                hum_vol = max(hum_vol, 0.032)
                hum_freq = 210.0
                crackle_vol = 0.0
            audio.set_ambient(hum_vol, hum_freq, crackle_vol)

            # 5. Composite Visual Layers (Background -> 3D Object -> Jutsu -> Particles -> Skeleton -> Subtitles -> Shake)
            frame = jutsu_renderer.render_background(frame, jutsu_state, tracking, now)
            frame = holo_renderer.render(frame, holo_state, active_theme=theme)
            frame = jutsu_renderer.render_foreground(frame, jutsu_state, now)
            frame = particles.update_and_render(
                frame, tracking, dt, (theme["left_hand"], theme["right_hand"])
            )
            if show_skeleton:
                frame = draw_hand_skeletons(frame, tracking, holo_state, active_theme=theme)
            frame = subtitle_fx.render(frame, now)
            frame = shake.apply(frame, dt)

            # Save Clean Recording BEFORE drawing live UI HUD / REC badge
            if recorder.is_recording:
                clean_rec_frame = (
                    _fit_frame_to_screen(frame, screen_w, screen_h) if is_fullscreen else frame
                )
                recorder.write(clean_rec_frame)

            # Draw Live UI HUD
            frame = draw_status_hud(
                frame,
                tracking,
                holo_state,
                huss_detector,
                fps=fps,
                muted=audio.muted,
                show_debug=show_debug,
                active_theme=theme,
                jutsu_state=jutsu_state,
                jutsu_enabled=jutsu_enabled,
                recording_elapsed=recorder.elapsed_sec if recorder.is_recording else None,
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
                    cv2.resizeWindow(config.WINDOW_NAME, cam.width, cam.height)
            elif key in (ord("c"), ord("C")):
                theme_idx = (theme_idx + 1) % len(config.COLOR_THEMES)
                audio.play_chime()
            elif key in (ord("j"), ord("J")):
                jutsu_enabled = not jutsu_enabled
                if not jutsu_enabled:
                    audio.stop_domain()
                    audio.stop_chidori()
            elif key in (ord("r"), ord("R")):
                rec_w = screen_w if is_fullscreen else cam.width
                rec_h = screen_h if is_fullscreen else cam.height
                recorder.toggle(rec_w, rec_h, audio)
            elif key in (ord("m"), ord("M")):
                audio.toggle_mute()
            elif key == ord(" "):
                streak = subtitle_fx.trigger(
                    now, direction="right_to_left", frame_shape=(fh, fw)
                )
                pitch = min(1.0 + (streak - 1) * config.HUSS_PITCH_STEP, config.HUSS_PITCH_MAX)
                audio.play(pitch=pitch)
    finally:
        recorder.stop(audio)
        cam.release()
        tracker.close()
        audio.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
