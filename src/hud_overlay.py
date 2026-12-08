"""Hand skeleton overlay, theme/jutsu status badge, REC pill, and debug HUD rendering."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

import config
from src.anime_jutsu import JutsuState
from src.gesture_3d import Holo3DState
from src.gesture_huss import HussGestureDetector
from src.tracker import TrackingFrame

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
FINGERTIP_INDICES = (4, 8, 12, 16, 20)


def draw_hand_skeletons(
    frame: np.ndarray,
    tracking: TrackingFrame,
    holo_state: Holo3DState,
    active_theme: dict | None = None,
) -> np.ndarray:
    """Draw themed hand skeletons and red fingertip landmarks."""
    theme = active_theme or config.COLOR_THEMES[0]
    for hand in tracking.hands:
        pts = np.round(hand.landmarks_px).astype(np.int32)
        color = theme["left_hand"] if hand.hand_id == "real_left" else theme["right_hand"]

        for i0, i1 in HAND_CONNECTIONS:
            cv2.line(frame, tuple(pts[i0]), tuple(pts[i1]), color, 2, cv2.LINE_AA)

        for idx, pt in enumerate(pts):
            if idx in FINGERTIP_INDICES:
                cv2.circle(frame, tuple(pt), 5, config.COLOR_FINGERTIP_BGR, -1, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 6, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, tuple(pt), 3, color, -1, cv2.LINE_AA)

        is_pinching = (
            holo_state.left_pinching
            if hand.hand_id == "real_left"
            else holo_state.right_pinching
        )
        if is_pinching:
            px, py = int(round(hand.pinch_point_px[0])), int(round(hand.pinch_point_px[1]))
            cv2.circle(frame, (px, py), 14, theme["sphere_hl"], 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)

    return frame


def draw_status_hud(
    frame: np.ndarray,
    tracking: TrackingFrame,
    holo_state: Holo3DState,
    huss_detector: HussGestureDetector,
    fps: float,
    muted: bool,
    show_debug: bool,
    active_theme: dict | None = None,
    jutsu_state: Optional[JutsuState] = None,
    jutsu_enabled: bool = True,
    recording_elapsed: Optional[float] = None,
) -> np.ndarray:
    """Draw top-left status badge, REC indicator (live only), footer hotkeys, and debug HUD."""
    theme = active_theme or config.COLOR_THEMES[0]
    fh, fw = frame.shape[:2]
    n_hands = len(tracking.hands)
    hand_word = "hand" if n_hands == 1 else "hands"

    if jutsu_state is not None and jutsu_state.active_label:
        mode_str = jutsu_state.active_label
    elif holo_state.mode_label == "IDLE" and n_hands == 2:
        mode_str = "Hands close = Elastic Rect | Pinch = Sphere"
    else:
        mode_str = holo_state.mode_label

    status_text = f"{n_hands} {hand_word} | {mode_str} | {theme['name']}"
    if not jutsu_enabled:
        status_text += " | Jutsu OFF"
    if muted:
        status_text += " | MUTED"

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(status_text, font, 0.52, 1)
    pad_x, pad_y = 14, 10
    bx1, by1 = 14, 14
    bx2, by2 = min(fw - 14, bx1 + tw + pad_x * 2), by1 + th + pad_y * 2

    roi = frame[by1:by2, bx1:bx2]
    frame[by1:by2, bx1:bx2] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (90, 95, 110), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        status_text,
        (bx1 + pad_x, by1 + pad_y + th),
        font,
        0.52,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )

    # Top-right ● REC indicator (never included in CleanVideoRecorder output)
    if recording_elapsed is not None:
        mins = int(recording_elapsed // 60)
        secs = int(recording_elapsed % 60)
        rec_txt = f"REC {mins:02d}:{secs:02d}"
        (rw, rh), _ = cv2.getTextSize(rec_txt, font, 0.55, 2)
        rx2, ry1 = fw - 14, 14
        rx1, ry2 = max(14, rx2 - rw - 44), ry1 + rh + 18
        r_roi = frame[ry1:ry2, rx1:rx2]
        frame[ry1:ry2, rx1:rx2] = cv2.addWeighted(r_roi, 0.30, np.zeros_like(r_roi), 0.70, 0)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (60, 60, 235), 1, cv2.LINE_AA)
        cv2.circle(frame, (rx1 + 16, (ry1 + ry2) // 2), 6, (40, 40, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, rec_txt, (rx1 + 30, ry1 + rh + 8), font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    hint = "[H] Skel  [D] Debug  [F] Full  [C] Theme  [J] Jutsu  [R] Rec  [M] Mute  [SPACE] Huss  [Q] Quit"
    (hw, hh), _ = cv2.getTextSize(hint, font, 0.43, 1)
    hx1, hy1 = 14, fh - hh - 20
    hx2, hy2 = min(fw - 14, hx1 + hw + 20), fh - 8
    roi_h = frame[hy1:hy2, hx1:hx2]
    frame[hy1:hy2, hx1:hx2] = cv2.addWeighted(roi_h, 0.45, np.zeros_like(roi_h), 0.55, 0)
    cv2.putText(frame, hint, (hx1 + 10, hy2 - 6), font, 0.43, (200, 210, 220), 1, cv2.LINE_AA)

    if show_debug:
        pose = tracking.pose
        mid_x = int(round(pose.torso_mid_x * fw))
        sw_px = pose.shoulder_width * fw
        l_cross = int(round(mid_x - config.HUSS_CROSS_MARGIN * sw_px))
        r_cross = int(round(mid_x + config.HUSS_CROSS_MARGIN * sw_px))

        cv2.line(frame, (mid_x, 60), (mid_x, fh - 50), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (l_cross, 90), (l_cross, fh - 80), (120, 120, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (r_cross, 90), (r_cross, fh - 80), (120, 120, 255), 1, cv2.LINE_AA)

        r_dbg = huss_detector.debug_info["real_right"]
        l_dbg = huss_detector.debug_info["real_left"]
        geom_dbg = ", ".join(
            f"{h.hand_id}:im={h.im_tip_dist_norm:.2f}/{h.im_v_angle_deg:.0f}deg/claw={h.claw_finger_count}"
            for h in tracking.hands
        )
        lines = [
            f"FPS: {fps:.1f} | Pose: {'OK' if pose.pose_detected else 'FALLBACK'} | Async: {config.USE_ASYNC_TRACKER}",
            f"Morph: {holo_state.morph_alpha:.2f} | Vis: {holo_state.visibility:.2f} | Sphere: {holo_state.sphere_growth:.2f}",
            f"Pinch: " + ", ".join(f"{k}={v:.2f}" for k, v in holo_state.pinch_ratios.items()),
            f"Jutsu geom: {geom_dbg}",
            f"R-Arm rel_x={r_dbg['rel_x']:+.2f} vel={r_dbg['vel_x']:+.2f} armed={r_dbg['armed']}",
            f"L-Arm rel_x={l_dbg['rel_x']:+.2f} vel={l_dbg['vel_x']:+.2f} armed={l_dbg['armed']}",
        ]
        y_txt = by2 + 26
        for line in lines:
            cv2.putText(frame, line, (18, y_txt), font, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (18, y_txt), font, 0.48, (140, 255, 220), 1, cv2.LINE_AA)
            y_txt += 21

    return frame
