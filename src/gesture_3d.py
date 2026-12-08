"""3D gesture state controller: elastic 3D curved gradient rectangle & interactive small-to-big sphere."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config
from src.tracker import TrackedHand, TrackingFrame


def smoothstep(x: float) -> float:
    t = float(np.clip(x, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to unit quaternion [w, x, y, z]."""
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-8))
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-8))
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-8))
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    qn = q / max(float(np.linalg.norm(q)), 1e-8)
    w, x, y, z = qn
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between two unit quaternions."""
    t = float(np.clip(t, 0.0, 1.0))
    qa = q0 / max(float(np.linalg.norm(q0)), 1e-8)
    qb = q1 / max(float(np.linalg.norm(q1)), 1e-8)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        out = qa + t * (qb - qa)
        return out / max(float(np.linalg.norm(out)), 1e-8)
    theta_0 = math.acos(min(dot, 1.0))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t
    sin_t = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_t / sin_0
    s1 = sin_t / sin_0
    return s0 * qa + s1 * qb


def euler_xyz_to_rotmat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


@dataclass
class Holo3DState:
    visible: bool
    visibility: float
    morph_alpha: float
    morph_eased: float
    mode_label: str
    is_charging: bool
    charge_progress: float
    center_3d: np.ndarray
    half_extents: np.ndarray
    sphere_radius: float
    rotation_mat: np.ndarray
    color_bgr: tuple[int, int, int]
    left_anchor_px: Optional[np.ndarray]
    right_anchor_px: Optional[np.ndarray]
    left_pinching: bool
    right_pinching: bool
    pinch_ratios: dict[str, float]
    using_pose_assist: bool = False
    sphere_growth: float = 0.0
    elastic_lag_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    elastic_arch_z: float = 0.0
    elastic_waist: float = 0.0
    elastic_twist_lr: tuple[float, float] = (0.0, 0.0)
    elastic_wave_phase: float = 0.0
    elastic_wave_amp: float = 0.0
    orbit_phase: float = 0.0
    orbit_speed: float = 1.0
    is_supercharged: bool = False


class Holo3DStateController:
    """Manages elastic 3D curved gradient rectangle, interactive sphere, and Hollow Purple fusion."""

    def __init__(self) -> None:
        self._pinch_state: dict[str, bool] = {"real_left": False, "real_right": False}
        self._pinch_counter: dict[str, int] = {"real_left": 0, "real_right": 0}

        self._rect_unlocked = False
        self._hands_close_since: Optional[float] = None
        self._last_active_time = -10.0

        self._sphere_active = False
        self._sphere_pinch_hand_id: Optional[str] = None
        self._pinch_baseline_ratio = 0.28
        self._pinch_start_span_px = 0.0
        self._open_palm_since: Optional[float] = None
        self._fist_frames = 0
        self._supercharge_until = -10.0

        self._visibility = 0.0
        self._morph_alpha = 0.0
        self._spin_angle = 0.0
        self._orbit_phase = 0.0
        self._orbit_speed = 1.0
        self._sphere_growth = 0.0
        self._prev_sphere_palm_px: Optional[np.ndarray] = None

        self._center_3d = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._half_extents = np.array([60.0, 40.0, 0.0], dtype=np.float64)
        self._sphere_radius = 20.0
        self._quat_curr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self._target_center = self._center_3d.copy()
        self._target_extents = self._half_extents.copy()
        self._target_radius = self._sphere_radius
        self._target_rect_quat = self._quat_curr.copy()

        # Elastic 3D physics state
        self._spring_pos = np.zeros(3, dtype=np.float64)
        self._spring_vel = np.zeros(3, dtype=np.float64)
        self._twist_l = 0.0
        self._twist_r = 0.0
        self._wave_phase = 0.0
        self._wave_amp = 0.0
        self._prev_palm_y: Optional[tuple[float, float]] = None

    def shatter(self, now: float) -> None:
        """Immediately shatter active 3D object (e.g. sliced by Huss swipe)."""
        self._visibility = 0.0
        self._rect_unlocked = False
        self._sphere_active = False
        self._sphere_pinch_hand_id = None
        self._hands_close_since = None
        self._open_palm_since = None
        self._supercharge_until = -10.0
        self._last_active_time = now - config.HOLO_GRACE_PERIOD_SEC - 1.0
        self._spring_vel.fill(0.0)

    def _update_pinch(self, hand: TrackedHand) -> bool:
        hid = hand.hand_id
        currently = self._pinch_state.get(hid, False)
        ratio = hand.pinch_ratio

        if not currently:
            if ratio < config.PINCH_ENTER_RATIO:
                self._pinch_counter[hid] = self._pinch_counter.get(hid, 0) + 1
                if self._pinch_counter[hid] >= config.PINCH_CONFIRM_FRAMES:
                    self._pinch_state[hid] = True
                    self._pinch_counter[hid] = 0
            else:
                self._pinch_counter[hid] = 0
        else:
            if ratio > config.PINCH_EXIT_RATIO:
                self._pinch_counter[hid] = self._pinch_counter.get(hid, 0) + 1
                if self._pinch_counter[hid] >= config.PINCH_CONFIRM_FRAMES:
                    self._pinch_state[hid] = False
                    self._pinch_counter[hid] = 0
            else:
                self._pinch_counter[hid] = 0

        return self._pinch_state[hid]

    @staticmethod
    def _inverse_project(u: float, v: float, z_world: float, fw: int, fh: int) -> np.ndarray:
        focal = config.FOV_FOCAL_FACTOR * max(fw, fh)
        z_eff = z_world + config.CAMERA_Z_OFFSET
        cx = fw * 0.5
        cy = fh * 0.5
        return np.array(
            [(u - cx) * z_eff / focal, (v - cy) * z_eff / focal, z_world],
            dtype=np.float64,
        )

    @staticmethod
    def _build_rect_basis(p_left: np.ndarray, p_right: np.ndarray) -> tuple[np.ndarray, float]:
        vec = p_right - p_left
        span_3d = float(np.linalg.norm(vec))
        if span_3d < 1e-4:
            ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            ex = vec / span_3d

        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(up, ex))) > 0.94:
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        ey = up - float(np.dot(up, ex)) * ex
        ey /= max(float(np.linalg.norm(ey)), 1e-6)
        ez = np.cross(ex, ey)
        ez /= max(float(np.linalg.norm(ez)), 1e-6)
        r_mat = np.column_stack([ex, ey, ez])
        return r_mat, span_3d

    @staticmethod
    def _hand_twist_angle(hand: TrackedHand) -> float:
        v = hand.landmarks_norm[9] - hand.landmarks_norm[0]
        pitch = math.atan2(float(v[2]) * 2.2, max(float(np.linalg.norm(v[:2])), 1e-4))
        return float(np.clip(pitch, -config.ELASTIC_MAX_TWIST_RAD, config.ELASTIC_MAX_TWIST_RAD))

    def update(
        self,
        frame: TrackingFrame,
        now: float,
        dt: float,
        huss_last_trigger_time: float,
        active_theme: dict | None = None,
        hollow_charging: bool = False,
        hollow_fused_center_px: Optional[np.ndarray] = None,
        suppress_holo: bool = False,
        suppress_hand_ids: set[str] | None = None,
    ) -> Holo3DState:
        dt = float(np.clip(dt, 1e-4, 0.1))
        theme = active_theme or config.COLOR_THEMES[0]
        fw, fh = frame.frame_w, frame.frame_h
        focal = config.FOV_FOCAL_FACTOR * max(fw, fh)
        world_per_px = config.CAMERA_Z_OFFSET / max(focal, 1.0)
        hands = frame.hands
        suppressed_ids = suppress_hand_ids or set()

        present_ids = {h.hand_id for h in hands}
        for hid in ("real_left", "real_right"):
            if hid not in present_ids:
                self._pinch_state[hid] = False
                self._pinch_counter[hid] = 0

        pinch_ratios: dict[str, float] = {}
        pinching_hands: list[TrackedHand] = []
        for hand in hands:
            pinch_ratios[hand.hand_id] = hand.pinch_ratio
            is_jutsu_posture = (
                hand.hand_id in suppressed_ids
                or (
                    hand.index_extended
                    and (not hand.ring_extended)
                    and (not hand.pinky_extended)
                    and hand.pinch_ratio > 0.24
                )
            )
            if is_jutsu_posture:
                self._pinch_state[hand.hand_id] = False
                self._pinch_counter[hand.hand_id] = 0
            elif self._update_pinch(hand):
                pinching_hands.append(hand)

        any_tight_pinch = len(pinching_hands) > 0
        suppressed_by_huss = (now - huss_last_trigger_time) < config.HUSS_SUPPRESS_3D_SEC

        # Handle Hollow Purple fusion trigger
        if hollow_fused_center_px is not None:
            self._sphere_active = True
            self._supercharge_until = now + config.HOLLOW_SUPERCHARGE_SEC
            self._morph_alpha = 1.0
            self._sphere_growth = 0.85
            fused_r_px = (
                config.SPHERE_MIN_RADIUS_PX
                + (config.SPHERE_MAX_RADIUS_PX - config.SPHERE_MIN_RADIUS_PX) * 0.85
            )
            self._target_radius = fused_r_px * world_per_px
            self._target_center = self._inverse_project(
                float(hollow_fused_center_px[0]), float(hollow_fused_center_px[1]), 0.0, fw, fh
            )
            self._center_3d = self._target_center.copy()
            self._sphere_radius = self._target_radius

        is_supercharged = now < self._supercharge_until

        left_anchor_px: Optional[np.ndarray] = None
        right_anchor_px: Optional[np.ndarray] = None
        left_pinching = False
        right_pinching = False

        hands_close = False
        d_px = 0.0
        p_l = np.zeros(3, dtype=np.float64)
        p_r = np.zeros(3, dtype=np.float64)
        r_rect = np.eye(3, dtype=np.float64)
        span_3d = 0.0

        if len(hands) == 2:
            h_left, h_right = hands[0], hands[1]
            left_anchor_px = h_left.palm_center_px.copy()
            right_anchor_px = h_right.palm_center_px.copy()
            left_pinching = self._pinch_state.get(h_left.hand_id, False)
            right_pinching = self._pinch_state.get(h_right.hand_id, False)

            d_px = float(np.linalg.norm(right_anchor_px - left_anchor_px))
            avg_palm = max(0.5 * (h_left.palm_scale_px + h_right.palm_scale_px), 12.0)
            hands_close = (
                (d_px < config.HANDS_CLOSE_RATIO * avg_palm)
                or (d_px < config.HANDS_CLOSE_FRAME_FRAC * fw)
            )

            dz = float(
                np.clip(
                    (h_right.palm_center_norm[2] - h_left.palm_center_norm[2]) * 260.0,
                    -0.32 * d_px,
                    0.32 * d_px,
                )
            )
            p_l = self._inverse_project(
                float(left_anchor_px[0]), float(left_anchor_px[1]), -0.5 * dz, fw, fh
            )
            p_r = self._inverse_project(
                float(right_anchor_px[0]), float(right_anchor_px[1]), 0.5 * dz, fw, fh
            )
            r_rect, span_3d = self._build_rect_basis(p_l, p_r)

        # Unlock small gradient rectangle simply by bringing both hands moderately close
        is_charging = False
        charge_progress = 0.0
        if (
            not hollow_charging
            and not self._sphere_active
            and not any_tight_pinch
            and not suppressed_by_huss
            and len(hands) == 2
            and hands_close
        ):
            if self._hands_close_since is None:
                self._hands_close_since = now
            charge_progress = float(
                np.clip(
                    (now - self._hands_close_since) / config.HANDS_CLOSE_HOLD_SEC,
                    0.0,
                    1.0,
                )
            )
            if charge_progress >= 1.0:
                self._rect_unlocked = True
        elif not self._sphere_active:
            self._hands_close_since = None

        # Sphere mode entry / persistence / exit (paused cleanly while Blue+Red orbs or Jutsu active)
        if hollow_charging or (suppress_holo and not is_supercharged):
            self._sphere_active = False
            self._rect_unlocked = False
            self._sphere_pinch_hand_id = None
            self._hands_close_since = None
            self._open_palm_since = None
            self._last_active_time = now - config.HOLO_GRACE_PERIOD_SEC - 1.0
        elif not self._sphere_active and any_tight_pinch:
            primary = min(pinching_hands, key=lambda h: h.pinch_ratio)
            self._sphere_active = True
            self._sphere_pinch_hand_id = primary.hand_id
            self._pinch_baseline_ratio = max(float(primary.pinch_ratio), 0.22)
            self._pinch_start_span_px = d_px if len(hands) == 2 else 0.0
            self._open_palm_since = None
            self._fist_frames = 0
            self._sphere_growth = 0.0
            min_r_world = config.SPHERE_MIN_RADIUS_PX * world_per_px
            self._target_radius = min_r_world
            if self._visibility < 0.05:
                self._morph_alpha = 1.0
                self._sphere_radius = min_r_world

        elif self._sphere_active and not is_supercharged:
            if len(hands) == 0:
                self._sphere_active = False
            elif len(hands) == 1:
                h_one = hands[0]
                self._sphere_pinch_hand_id = h_one.hand_id
                self._open_palm_since = None
                if h_one.index_curled and h_one.other_fingers_extended == 0:
                    self._fist_frames += 1
                    if self._fist_frames >= 4:
                        self._sphere_active = False
                else:
                    self._fist_frames = 0
            elif len(hands) == 2:
                self._fist_frames = 0
                both_flat_open = (not any_tight_pinch) and all(
                    h.other_fingers_extended == 3
                    and (not h.index_curled)
                    and h.pinch_ratio > config.PINCH_EXIT_RATIO
                    for h in hands
                )
                close_unpinched = (not any_tight_pinch) and hands_close
                if both_flat_open or close_unpinched:
                    if self._open_palm_since is None:
                        self._open_palm_since = now
                    hold_needed = 0.08 if close_unpinched else config.OPEN_PALM_EXIT_HOLD_SEC
                    if (now - self._open_palm_since) >= hold_needed:
                        self._sphere_active = False
                        self._rect_unlocked = True
                        self._open_palm_since = None
                else:
                    self._open_palm_since = None

        target_active = False
        target_morph = self._morph_alpha
        in_locked_rect = False
        hand_motion_boost = 0.0

        if not hollow_charging and not (suppress_holo and not is_supercharged) and self._sphere_active and (len(hands) > 0 or is_supercharged):
            target_active = True
            target_morph = 1.0
            if self._visibility < 0.04:
                self._morph_alpha = 1.0

            if is_supercharged:
                self._sphere_growth = max(self._sphere_growth, 0.85)
                radius_px = (
                    config.SPHERE_MIN_RADIUS_PX
                    + (config.SPHERE_MAX_RADIUS_PX - config.SPHERE_MIN_RADIUS_PX)
                    * self._sphere_growth
                )
                self._target_radius = radius_px * world_per_px
                if len(hands) == 2:
                    self._target_center = 0.5 * (p_l + p_r)
                elif len(hands) == 1:
                    self._target_center = self._inverse_project(
                        float(hands[0].pinch_point_px[0]),
                        float(hands[0].pinch_point_px[1]),
                        0.0,
                        fw,
                        fh,
                    )
            else:
                p_hand = next(
                    (h for h in hands if h.hand_id == self._sphere_pinch_hand_id),
                    pinching_hands[0] if pinching_hands else hands[0],
                )
                self._sphere_pinch_hand_id = p_hand.hand_id

                if self._prev_sphere_palm_px is not None:
                    spd_px = float(np.linalg.norm(p_hand.palm_center_px - self._prev_sphere_palm_px)) / dt
                    hand_motion_boost = float(np.clip(spd_px / 320.0, 0.0, 2.5))
                self._prev_sphere_palm_px = p_hand.palm_center_px.copy()

                pinch_open = float(
                    np.clip(
                        (p_hand.pinch_ratio - self._pinch_baseline_ratio)
                        / max(config.PINCH_OPEN_DELTA_MAX, 1e-4),
                        0.0,
                        1.0,
                    )
                )
                if len(hands) == 2 and left_pinching and right_pinching and self._pinch_start_span_px > 0.0:
                    hand_spread = float(
                        np.clip(
                            (d_px - self._pinch_start_span_px) / config.PINCH_SPREAD_MAX_DELTA_PX,
                            0.0,
                            1.0,
                        )
                    )
                else:
                    hand_spread = 0.0

                self._sphere_growth = max(pinch_open, hand_spread)
                radius_px = (
                    config.SPHERE_MIN_RADIUS_PX
                    + (config.SPHERE_MAX_RADIUS_PX - config.SPHERE_MIN_RADIUS_PX)
                    * self._sphere_growth
                )
                self._target_radius = radius_px * world_per_px

                if len(hands) == 2:
                    self._target_center = 0.5 * (p_l + p_r)
                    self._target_rect_quat = rotmat_to_quat(r_rect)
                    hx = max(0.5 * span_3d, 6.0)
                    hy = float(
                        np.clip(
                            config.RECT_ASPECT_RATIO * span_3d,
                            18.0 * world_per_px,
                            210.0 * world_per_px,
                        )
                    )
                    self._target_extents = np.array([hx, hy, 0.0], dtype=np.float64)
                else:
                    if p_hand.palm_center_px[0] < fw * 0.5:
                        left_anchor_px = p_hand.pinch_point_px.copy()
                    else:
                        right_anchor_px = p_hand.pinch_point_px.copy()
                    self._target_center = self._inverse_project(
                        float(p_hand.pinch_point_px[0]),
                        float(p_hand.pinch_point_px[1]),
                        0.0,
                        fw,
                        fh,
                    )

        elif not hollow_charging and not suppress_holo and len(hands) == 2 and not suppressed_by_huss:
            self._prev_sphere_palm_px = None
            if self._rect_unlocked:
                target_active = True
                target_morph = 0.0
                if self._visibility < 0.04:
                    self._morph_alpha = 0.0

                self._target_center = 0.5 * (p_l + p_r)
                self._target_rect_quat = rotmat_to_quat(r_rect)

                hx = max(0.5 * span_3d, 6.0)
                hy = float(
                    np.clip(
                        config.RECT_ASPECT_RATIO * span_3d,
                        18.0 * world_per_px,
                        210.0 * world_per_px,
                    )
                )
                self._target_extents = np.array([hx, hy, 0.0], dtype=np.float64)
                self._target_radius = config.SPHERE_MIN_RADIUS_PX * world_per_px
                self._sphere_growth = 0.0
                in_locked_rect = True
            elif hands_close:
                is_charging = True

        elif len(hands) == 1:
            self._prev_sphere_palm_px = None
            h_single = hands[0]
            if h_single.palm_center_px[0] < fw * 0.5:
                left_anchor_px = h_single.palm_center_px.copy()
            else:
                right_anchor_px = h_single.palm_center_px.copy()
        else:
            self._prev_sphere_palm_px = None

        # Visibility + Grace Period
        if hollow_charging or (suppress_holo and not is_supercharged):
            vis_target = 0.0
        elif target_active:
            self._last_active_time = now
            vis_target = 1.0
        elif (now - self._last_active_time) <= config.HOLO_GRACE_PERIOD_SEC:
            vis_target = 1.0
        else:
            vis_target = 0.0

        if suppress_holo and not is_supercharged:
            vis_speed = 26.0
        else:
            vis_speed = (
                config.VISIBILITY_IN_SPEED if vis_target > self._visibility else config.VISIBILITY_OUT_SPEED
            )
        self._visibility += (vis_target - self._visibility) * (1.0 - math.exp(-vis_speed * dt))
        if self._visibility < 0.02 and vis_target == 0.0:
            self._visibility = 0.0
            if not is_charging:
                self._rect_unlocked = False
                self._sphere_active = False
                self._sphere_pinch_hand_id = None
                self._open_palm_since = None
                self._prev_palm_y = None
                self._spring_vel.fill(0.0)

        # Smooth Morph Alpha
        self._morph_alpha += (target_morph - self._morph_alpha) * (
            1.0 - math.exp(-config.MORPH_SPEED * dt)
        )
        self._morph_alpha = float(np.clip(self._morph_alpha, 0.0, 1.0))
        e = smoothstep(self._morph_alpha)

        # Sphere Ambient + Interactive Spin & Orbit Speed
        target_orbit_speed = (
            1.0
            + 2.4 * self._sphere_growth
            + 1.2 * hand_motion_boost
            + (1.8 if is_supercharged else 0.0)
        )
        self._orbit_speed += (target_orbit_speed - self._orbit_speed) * (1.0 - math.exp(-8.0 * dt))
        self._spin_angle = (
            self._spin_angle + config.SPHERE_AUTO_SPIN_RAD_PER_SEC * self._orbit_speed * dt
        ) % (2.0 * math.pi)
        self._orbit_phase = (self._orbit_phase + 2.2 * self._orbit_speed * dt) % (2.0 * math.pi)

        q_sphere = rotmat_to_quat(euler_xyz_to_rotmat(0.28, self._spin_angle, 0.12))
        q_target = quat_slerp(self._target_rect_quat, q_sphere, e)

        fresh_spawn = self._visibility < 0.05 and target_active
        if fresh_spawn:
            self._center_3d = self._target_center.copy()
            self._half_extents = self._target_extents.copy()
            self._sphere_radius = self._target_radius
            self._quat_curr = q_target.copy()
            self._spring_pos = self._center_3d.copy()
            self._spring_vel.fill(0.0)
        elif in_locked_rect and e < 0.02:
            self._center_3d = self._target_center.copy()
            self._half_extents = self._target_extents.copy()
            self._sphere_radius = self._target_radius
            self._quat_curr = q_target.copy()
        else:
            k_pos = 16.0 + 28.0 * (1.0 - e)
            k_scale = 16.0 + 24.0 * (1.0 - e)
            k_rot = 14.0 + 26.0 * (1.0 - e)
            a_pos = 1.0 - math.exp(-k_pos * dt)
            a_scale = 1.0 - math.exp(-k_scale * dt)
            a_rot = 1.0 - math.exp(-k_rot * dt)

            self._center_3d += (self._target_center - self._center_3d) * a_pos
            self._half_extents += (self._target_extents - self._half_extents) * a_scale
            self._sphere_radius += (self._target_radius - self._sphere_radius) * a_scale
            self._quat_curr = quat_slerp(self._quat_curr, q_target, a_rot)

        rot_mat = quat_to_rotmat(self._quat_curr)

        # 2nd-order spring-damper inertia for rubbery center bounce & bend
        dt_phys = min(dt, 0.035)
        acc = (
            config.ELASTIC_SPRING_K * (self._center_3d - self._spring_pos)
            - config.ELASTIC_SPRING_DAMP * self._spring_vel
        )
        self._spring_vel += acc * dt_phys
        self._spring_pos += self._spring_vel * dt_phys
        lag_world = self._spring_pos - self._center_3d
        max_lag = config.ELASTIC_MAX_LAG_WORLD * world_per_px
        lag_norm = float(np.linalg.norm(lag_world))
        if lag_norm > max_lag and lag_norm > 1e-6:
            lag_world *= max_lag / lag_norm
            self._spring_pos = self._center_3d + lag_world
        lag_local = rot_mat.T @ lag_world.astype(np.float32)

        # 3D arch, stretch waist, wrist twist torsion, and subtle elastic wave
        stretch = float(np.clip((d_px - 140.0) / 460.0, 0.0, 1.0)) if len(hands) == 2 else 0.4
        compress = 1.0 - stretch
        arch_factor = config.ELASTIC_BASE_ARCH_RATIO + config.ELASTIC_COMPRESS_ARCH_BOOST * compress
        elastic_arch_z = -(
            arch_factor * max(float(self._half_extents[1]), 0.35 * float(self._half_extents[0]))
            + 0.38 * abs(float(lag_local[1]))
        )
        elastic_waist = config.ELASTIC_WAIST_MAX * stretch - 0.08 * compress

        if len(hands) == 2:
            h_left, h_right = hands[0], hands[1]
            vy_shear = 0.0
            curr_y = (float(h_left.palm_center_px[1]), float(h_right.palm_center_px[1]))
            if self._prev_palm_y is not None:
                v_l = (curr_y[0] - self._prev_palm_y[0]) / dt
                v_r = (curr_y[1] - self._prev_palm_y[1]) / dt
                vy_shear = float(np.clip((v_l - v_r) / 1400.0, -0.35, 0.35))
            self._prev_palm_y = curr_y

            raw_tl = float(
                np.clip(
                    self._hand_twist_angle(h_left) + vy_shear,
                    -config.ELASTIC_MAX_TWIST_RAD,
                    config.ELASTIC_MAX_TWIST_RAD,
                )
            )
            raw_tr = float(
                np.clip(
                    self._hand_twist_angle(h_right) - vy_shear,
                    -config.ELASTIC_MAX_TWIST_RAD,
                    config.ELASTIC_MAX_TWIST_RAD,
                )
            )
            a_twist = 1.0 - math.exp(-10.0 * dt)
            self._twist_l += (raw_tl - self._twist_l) * a_twist
            self._twist_r += (raw_tr - self._twist_r) * a_twist
        else:
            self._prev_palm_y = None
            a_twist = 1.0 - math.exp(-8.0 * dt)
            self._twist_l *= 1.0 - a_twist
            self._twist_r *= 1.0 - a_twist

        self._wave_phase = (self._wave_phase + 5.5 * dt) % (2.0 * math.pi)
        target_wave_amp = min(
            14.0 * world_per_px,
            0.22 * float(np.linalg.norm(lag_local)) + 2.5 * world_per_px,
        )
        self._wave_amp += (target_wave_amp - self._wave_amp) * (1.0 - math.exp(-10.0 * dt))

        c0 = np.array(theme["rect_accent"], dtype=np.float32)
        c1 = np.array((255, 70, 185) if is_supercharged else theme["sphere"], dtype=np.float32)
        color_bgr = tuple(int(round(v)) for v in ((1.0 - e) * c0 + e * c1))

        if is_charging and self._visibility <= 0.02:
            mode_label = "HANDS SUMMONING"
        elif self._visibility <= 0.01:
            mode_label = "IDLE"
        elif e < 0.08:
            mode_label = "ELASTIC 3D RECT"
        elif e > 0.92:
            mode_label = "HOLLOW PURPLE" if is_supercharged else "3D SPHERE"
        else:
            mode_label = "MORPHING"

        return Holo3DState(
            visible=self._visibility > 0.01,
            visibility=float(self._visibility),
            morph_alpha=float(self._morph_alpha),
            morph_eased=float(e),
            mode_label=mode_label,
            is_charging=is_charging,
            charge_progress=charge_progress,
            center_3d=self._center_3d.astype(np.float32),
            half_extents=self._half_extents.astype(np.float32),
            sphere_radius=float(self._sphere_radius),
            rotation_mat=rot_mat,
            color_bgr=color_bgr,
            left_anchor_px=left_anchor_px,
            right_anchor_px=right_anchor_px,
            left_pinching=left_pinching,
            right_pinching=right_pinching,
            pinch_ratios=pinch_ratios,
            using_pose_assist=False,
            sphere_growth=float(self._sphere_growth),
            elastic_lag_local=lag_local.astype(np.float32),
            elastic_arch_z=float(elastic_arch_z),
            elastic_waist=float(elastic_waist),
            elastic_twist_lr=(float(self._twist_l), float(self._twist_r)),
            elastic_wave_phase=float(self._wave_phase),
            elastic_wave_amp=float(self._wave_amp),
            orbit_phase=float(self._orbit_phase),
            orbit_speed=float(self._orbit_speed),
            is_supercharged=is_supercharged,
        )
