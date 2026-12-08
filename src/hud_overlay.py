"""Hand skeleton overlay, status badge, and debug HUD rendering."""

from __future__ import annotations

import cv2
import numpy as np

import config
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
) -> np.ndarray:
    """Draw neon cyan/green hand skeletons and red fingertip landmarks."""
    for hand in tracking.hands:
        pts = np.round(hand.landmarks_px).astype(np.int32)
        color = (
            config.COLOR_LEFT_HAND_BGR
            if hand.hand_id == "real_left"
            else config.COLOR_RIGHT_HAND_BGR
        )

        for i0, i1 in HAND_CONNECTIONS:
            cv2.line(frame, tuple(pts[i0]), tuple(pts[i1]), color, 2, cv2.LINE_AA)

        for idx, pt in enumerate(pts):
            if idx in FINGERTIP_INDICES:
                cv2.circle(frame, tuple(pt), 5, config.COLOR_FINGERTIP_BGR, -1, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 6, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, tuple(pt), 3, color, -1, cv2.LINE_AA)

        # Highlight active pinch point
        is_pinching = (
            holo_state.left_pinching
            if hand.hand_id == "real_left"
            else holo_state.right_pinching
        )
        if is_pinching:
            px, py = int(round(hand.pinch_point_px[0])), int(round(hand.pinch_point_px[1]))
            cv2.circle(frame, (px, py), 14, config.COLOR_SPHERE_HIGHLIGHT_BGR, 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)

    if holo_state.using_pose_assist:
        for anchor in (holo_state.left_anchor_px, holo_state.right_anchor_px):
            if anchor is not None:
                ax, ay = int(round(anchor[0])), int(round(anchor[1]))
                cv2.circle(frame, (ax, ay), 16, config.COLOR_CUBE_BGR, 2, cv2.LINE_AA)
                cv2.circle(frame, (ax, ay), 5, (255, 255, 255), -1, cv2.LINE_AA)

    return frame


def draw_status_hud(
    frame: np.ndarray,
    tracking: TrackingFrame,
    holo_state: Holo3DState,
    huss_detector: HussGestureDetector,
    fps: float,
    muted: bool,
    show_debug: bool,
) -> np.ndarray:
    """Draw top-left status badge, subtle summon hint, footer hotkeys, and optional debug HUD."""
    fh, fw = frame.shape[:2]
    n_hands = 2 if holo_state.using_pose_assist else len(tracking.hands)
    hand_word = "hand" if n_hands == 1 else "hands"
    assist_tag = " (palms assist)" if holo_state.using_pose_assist else ""

    if holo_state.mode_label == "IDLE" and n_hands == 2:
        status_text = (
            f"{n_hands} {hand_word} detected{assist_tag} | "
            "Bring hands close for Gradient Rect or Pinch to grow Purple Sphere"
        )
    else:
        status_text = f"{n_hands} {hand_word} detected{assist_tag} | Mode: {holo_state.mode_label}"

    if muted:
        status_text += " | MUTED"

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(status_text, font, 0.55, 1)
    pad_x, pad_y = 14, 10
    bx1, by1 = 14, 14
    bx2, by2 = min(fw - 14, bx1 + tw + pad_x * 2), by1 + th + pad_y * 2

    roi = frame[by1:by2, bx1:bx2]
    dark = np.zeros_like(roi)
    frame[by1:by2, bx1:bx2] = cv2.addWeighted(roi, 0.35, dark, 0.65, 0)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (90, 95, 110), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        status_text,
        (bx1 + pad_x, by1 + pad_y + th),
        font,
        0.55,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )

    # Compact footer hotkey hint
    hint = "[H] Skeleton   [D] Debug   [F] Fullscreen   [M] Mute   [SPACE] Test Huss   [Q/ESC] Quit"
    (hw, hh), _ = cv2.getTextSize(hint, font, 0.45, 1)
    hx1, hy1 = 14, fh - hh - 20
    hx2, hy2 = min(fw - 14, hx1 + hw + 20), fh - 8
    roi_h = frame[hy1:hy2, hx1:hx2]
    frame[hy1:hy2, hx1:hx2] = cv2.addWeighted(roi_h, 0.45, np.zeros_like(roi_h), 0.55, 0)
    cv2.putText(frame, hint, (hx1 + 10, hy2 - 6), font, 0.45, (200, 210, 220), 1, cv2.LINE_AA)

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
        lines = [
            f"FPS: {fps:.1f} | Pose: {'OK' if pose.pose_detected else 'FALLBACK'}",
            f"Morph alpha: {holo_state.morph_alpha:.2f} | Vis: {holo_state.visibility:.2f} | Sphere growth: {holo_state.sphere_growth:.2f}",
            f"Pinch ratios: " + ", ".join(f"{k}={v:.2f}" for k, v in holo_state.pinch_ratios.items()),
            f"R-Arm rel_x={r_dbg['rel_x']:+.2f} vel={r_dbg['vel_x']:+.2f} armed={r_dbg['armed']}",
            f"L-Arm rel_x={l_dbg['rel_x']:+.2f} vel={l_dbg['vel_x']:+.2f} armed={l_dbg['armed']}",
        ]
        y_txt = by2 + 26
        for line in lines:
            cv2.putText(frame, line, (18, y_txt), font, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (18, y_txt), font, 0.50, (140, 255, 220), 1, cv2.LINE_AA)
            y_txt += 22

    return frame
