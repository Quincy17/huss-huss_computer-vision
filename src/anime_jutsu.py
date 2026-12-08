"""Anime Jutsu detector & renderer: Hollow Purple, Domain Expansion (Infinite Void), Chidori, Finger Gun."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

import config
from src.tracker import TrackedHand, TrackingFrame


@dataclass
class JutsuState:
    domain_alpha: float = 0.0
    domain_active: bool = False
    hollow_phase: str = "NONE"  # "NONE", "CHARGING", "FUSED"
    hollow_blue_px: Optional[np.ndarray] = None
    hollow_red_px: Optional[np.ndarray] = None
    hollow_merge_px: Optional[np.ndarray] = None
    hollow_supercharge_left: float = 0.0
    chidori_hands: list[TrackedHand] = field(default_factory=list)
    chidori_active: bool = False
    gun_hands: list[tuple[TrackedHand, np.ndarray]] = field(default_factory=list)
    suppress_holo: bool = False
    suppress_hand_ids: set[str] = field(default_factory=set)
    active_label: str = ""
    events: list[tuple[str, dict]] = field(default_factory=list)


class AnimeJutsuController:
    """Detects Hollow Purple, Domain Expansion (crossed fingers), Chidori (claw), and Finger Gun."""

    def __init__(self) -> None:
        self._domain_since: Optional[float] = None
        self._domain_alpha = 0.0
        self._domain_was_active = False
        self._chidori_was_active = False
        self._suppress_holo_until = -10.0

        self._chidori_since: dict[str, Optional[float]] = {"real_left": None, "real_right": None}

        self._pinch_state: dict[str, bool] = {"real_left": False, "real_right": False}
        self._pinch_counter: dict[str, int] = {"real_left": 0, "real_right": 0}
        self._hollow_charging_last_t = -10.0
        self._hollow_supercharge_until = -10.0
        self._hollow_merge_px: Optional[np.ndarray] = None

        self._prev_gun_tip_y: dict[str, float] = {}
        self._prev_gun_thumb_pip: dict[str, float] = {}
        self._bang_cooldown_until: dict[str, float] = {"real_left": 0.0, "real_right": 0.0}

    def _update_pinch(self, hand: TrackedHand) -> bool:
        hid = hand.hand_id
        currently = self._pinch_state.get(hid, False)
        if not currently:
            if hand.pinch_ratio < config.PINCH_ENTER_RATIO:
                self._pinch_counter[hid] = self._pinch_counter.get(hid, 0) + 1
                if self._pinch_counter[hid] >= config.PINCH_CONFIRM_FRAMES:
                    self._pinch_state[hid] = True
                    self._pinch_counter[hid] = 0
            else:
                self._pinch_counter[hid] = 0
        else:
            if hand.pinch_ratio > 0.46:
                self._pinch_counter[hid] = self._pinch_counter.get(hid, 0) + 1
                if self._pinch_counter[hid] >= config.PINCH_CONFIRM_FRAMES:
                    self._pinch_state[hid] = False
                    self._pinch_counter[hid] = 0
            else:
                self._pinch_counter[hid] = 0
        return self._pinch_state[hid]

    def update(self, frame: TrackingFrame, now: float, dt: float) -> JutsuState:
        dt = float(np.clip(dt, 1e-4, 0.1))
        fw = frame.frame_w
        hands = frame.hands
        present_ids = {h.hand_id for h in hands}
        events: list[tuple[str, dict]] = []

        for hid in ("real_left", "real_right"):
            if hid not in present_ids:
                self._pinch_state[hid] = False
                self._pinch_counter[hid] = 0
                self._chidori_since[hid] = None
                self._prev_gun_tip_y.pop(hid, None)
                self._prev_gun_thumb_pip.pop(hid, None)

        pinch_map = {h.hand_id: self._update_pinch(h) for h in hands}

        # 1. Domain Expansion (crossed / pressed index & middle fingers)
        domain_pose_found = False
        suppress_hand_ids: set[str] = set()

        for hand in hands:
            two_up = (
                hand.index_extended
                and hand.middle_extended
                and (not hand.ring_extended)
                and (not hand.pinky_extended)
                and hand.pinch_ratio > 0.25
            )
            if not two_up:
                continue

            is_domain = hand.im_crossed or (
                hand.im_tip_dist_norm < config.DOMAIN_TIP_DIST_MAX
                and hand.im_v_angle_deg < config.DOMAIN_V_ANGLE_MAX_DEG
            )
            if is_domain:
                suppress_hand_ids.add(hand.hand_id)
                domain_pose_found = True

        domain_active = False
        if domain_pose_found:
            if self._domain_since is None:
                self._domain_since = now
            if (now - self._domain_since) >= config.DOMAIN_HOLD_SEC:
                domain_active = True
        else:
            self._domain_since = None

        if domain_active and not self._domain_was_active:
            events.append(("domain_enter", {}))
        elif (not domain_active) and self._domain_was_active:
            events.append(("domain_exit", {}))
        self._domain_was_active = domain_active

        domain_target = 1.0 if domain_active else 0.0
        dom_rate = 6.5 if domain_active else 3.2
        self._domain_alpha += (domain_target - self._domain_alpha) * (1.0 - math.exp(-dom_rate * dt))
        if self._domain_alpha < 0.01 and not domain_active:
            self._domain_alpha = 0.0

        # 2. Hollow Purple (Blue + Red separate pinches -> bring together -> Fusion!)
        hollow_phase = "NONE"
        hollow_blue_px: Optional[np.ndarray] = None
        hollow_red_px: Optional[np.ndarray] = None

        if len(hands) == 2 and all(pinch_map.get(h.hand_id, False) for h in hands):
            h_l, h_r = hands[0], hands[1]
            d_px = float(np.linalg.norm(h_r.pinch_point_px - h_l.pinch_point_px))
            if d_px >= config.HOLLOW_SEPARATE_FRAME_FRAC * fw:
                hollow_phase = "CHARGING"
                hollow_blue_px = h_l.pinch_point_px.copy()
                hollow_red_px = h_r.pinch_point_px.copy()
                self._hollow_charging_last_t = now
            elif d_px <= config.HOLLOW_MERGE_FRAME_FRAC * fw and (
                (now - self._hollow_charging_last_t) <= 0.55
            ):
                if now >= self._hollow_supercharge_until - (config.HOLLOW_SUPERCHARGE_SEC - 0.5):
                    mid = 0.5 * (h_l.pinch_point_px + h_r.pinch_point_px)
                    self._hollow_merge_px = mid.copy()
                    self._hollow_supercharge_until = now + config.HOLLOW_SUPERCHARGE_SEC
                    self._hollow_charging_last_t = -10.0
                    events.append(("hollow_merge", {"center_px": mid.copy()}))

        if now < self._hollow_supercharge_until:
            hollow_phase = "FUSED"
            if len(hands) == 2:
                self._hollow_merge_px = 0.5 * (hands[0].palm_center_px + hands[1].palm_center_px)
            elif len(hands) == 1:
                self._hollow_merge_px = hands[0].pinch_point_px.copy()

        # 3. Chidori (front-facing / 3D claw pose) & 4. Finger Gun ("BANG!")
        chidori_hands: list[TrackedHand] = []
        gun_hands: list[tuple[TrackedHand, np.ndarray]] = []

        for hand in hands:
            hid = hand.hand_id
            is_two_finger = (
                hand.index_extended
                and hand.middle_extended
                and (not hand.ring_extended)
                and (not hand.pinky_extended)
            )
            is_gun_pose = (
                hand.index_extended
                and (not hand.middle_extended)
                and (not hand.ring_extended)
                and (not hand.pinky_extended)
                and (hand.thumb_out_ratio > 0.36 or hand.pinch_ratio > 0.25)
            )

            if is_gun_pose:
                suppress_hand_ids.add(hid)
                aim = hand.landmarks_px[8] - hand.landmarks_px[5]
                norm_a = float(np.linalg.norm(aim))
                aim_dir = (aim / norm_a) if norm_a > 1e-4 else np.array([1.0, 0.0], dtype=np.float32)
                gun_hands.append((hand, aim_dir.astype(np.float32)))

                tip_y = float(hand.landmarks_px[8, 1])
                thumb_pip = hand.thumb_to_index_pip_ratio
                fired = False
                if hid in self._prev_gun_tip_y and now >= self._bang_cooldown_until[hid]:
                    vy_tip = (tip_y - self._prev_gun_tip_y[hid]) / dt
                    recoil = vy_tip < -config.BANG_RECOIL_VEL_RATIO * max(hand.palm_scale_px, 20.0)
                    thumb_snap = (
                        self._prev_gun_thumb_pip.get(hid, 0.0) > 0.50
                        and thumb_pip < config.BANG_THUMB_DROP_RATIO
                    )
                    if recoil or thumb_snap:
                        fired = True
                        self._bang_cooldown_until[hid] = now + config.BANG_COOLDOWN_SEC
                self._prev_gun_tip_y[hid] = tip_y
                self._prev_gun_thumb_pip[hid] = thumb_pip

                if fired:
                    events.append(
                        (
                            "bang_fire",
                            {
                                "origin_px": hand.landmarks_px[8].copy(),
                                "dir_vec": aim_dir.astype(np.float32),
                            },
                        )
                    )
                self._chidori_since[hid] = None
                continue
            else:
                self._prev_gun_tip_y.pop(hid, None)
                self._prev_gun_thumb_pip.pop(hid, None)

            is_claw = (
                (not is_two_finger)
                and (not pinch_map.get(hid, False))
                and hand.pinch_ratio > 0.50
                and hand.thumb_out_ratio > 0.50
                and hand.claw_finger_count >= 3
            )
            if is_claw:
                suppress_hand_ids.add(hid)
                if self._chidori_since[hid] is None:
                    self._chidori_since[hid] = now
                if (now - self._chidori_since[hid]) >= config.CHIDORI_HOLD_SEC:
                    chidori_hands.append(hand)
            else:
                self._chidori_since[hid] = None

        chidori_active = len(chidori_hands) > 0
        if chidori_active and not self._chidori_was_active:
            events.append(("chidori_enter", {}))
        elif (not chidori_active) and self._chidori_was_active:
            events.append(("chidori_exit", {}))
        self._chidori_was_active = chidori_active

        any_bang = any(ev[0] == "bang_fire" for ev in events)
        if hollow_phase == "NONE" and (
            domain_active
            or len(gun_hands) > 0
            or chidori_active
            or len(suppress_hand_ids) > 0
            or any_bang
        ):
            self._suppress_holo_until = now + config.JUTSU_SUPPRESS_HOLO_COOLDOWN_SEC

        suppress_holo = (hollow_phase == "NONE") and (
            (now < self._suppress_holo_until) or bool(suppress_hand_ids)
        )

        labels: list[str] = []
        if domain_active:
            labels.append("DOMAIN EXPANSION")
        if hollow_phase == "CHARGING":
            labels.append("BLUE + RED")
        elif hollow_phase == "FUSED":
            labels.append("HOLLOW PURPLE")
        if chidori_hands:
            labels.append("CHIDORI")
        if gun_hands:
            labels.append("FINGER GUN")

        return JutsuState(
            domain_alpha=float(self._domain_alpha),
            domain_active=domain_active,
            hollow_phase=hollow_phase,
            hollow_blue_px=hollow_blue_px,
            hollow_red_px=hollow_red_px,
            hollow_merge_px=self._hollow_merge_px,
            hollow_supercharge_left=max(0.0, self._hollow_supercharge_until - now),
            chidori_hands=chidori_hands,
            chidori_active=chidori_active,
            gun_hands=gun_hands,
            suppress_holo=suppress_holo,
            suppress_hand_ids=suppress_hand_ids,
            active_label=" + ".join(labels),
            events=events,
        )


class AnimeJutsuRenderer:
    """Renders segmented Infinite Void Domain Expansion background and foreground anime jutsu VFX."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(777)
        self._stars = np.stack(
            [
                self._rng.uniform(0.18, 0.96, 60),
                self._rng.uniform(0.0, 2.0 * math.pi, 60),
                self._rng.uniform(0.25, 0.95, 60),
                self._rng.uniform(1.2, 2.8, 60),
            ],
            axis=1,
        ).astype(np.float32)
        self._void_canvas_cache: dict[tuple[int, int], np.ndarray] = {}
        self._dist_norm_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_infinite_void_canvas(self, fw: int, fh: int) -> np.ndarray:
        """Build & cache seamless 16:9 Infinite Void black-hole + ink-splatter canvas."""
        key = (fw, fh)
        if key in self._void_canvas_cache:
            return self._void_canvas_cache[key]

        canvas = np.zeros((fh, fw, 3), dtype=np.float32)

        if config.DOMAIN_BG_IMAGE_PATH.exists():
            src = cv2.imread(str(config.DOMAIN_BG_IMAGE_PATH))
            if src is not None:
                # Reference art is portrait (9:16). Rotate 90 deg so it becomes a native landscape (16:9)
                # Infinite Void with the black hole kept circular and centered.
                if src.shape[0] > src.shape[1]:
                    src = cv2.rotate(src, cv2.ROTATE_90_CLOCKWISE)
                sh, sw = src.shape[:2]
                # Cover-fit to the frame (no distortion), center-cropped
                scale = max(fw / float(sw), fh / float(sh))
                new_w = max(fw, int(round(sw * scale)))
                new_h = max(fh, int(round(sh * scale)))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                resized = cv2.resize(src, (new_w, new_h), interpolation=interp)
                x0 = (new_w - fw) // 2
                y0 = (new_h - fh) // 2
                out = np.ascontiguousarray(resized[y0 : y0 + fh, x0 : x0 + fw])
                self._void_canvas_cache[key] = out
                return out

        # Procedural fallback matching the Infinite Void black hole + ink-splatter aesthetic
        cx, cy = fw // 2, fh // 2
        r_hole = int(min(fw, fh) * 0.16)
        cv2.circle(canvas, (cx, cy), int(r_hole * 1.9), (210, 180, 110), 18, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), int(r_hole * 1.45), (255, 240, 220), 10, cv2.LINE_AA)
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=14.0)
        cv2.circle(canvas, (cx, cy), r_hole, (0, 0, 0), -1, cv2.LINE_AA)
        out = np.clip(canvas, 0, 255).astype(np.uint8)
        self._void_canvas_cache[key] = out
        return out

    def _get_dist_norm(self, fw: int, fh: int) -> np.ndarray:
        key = (fw, fh)
        if key not in self._dist_norm_cache:
            ys = (np.arange(fh, dtype=np.float32) - fh * 0.5)[:, None]
            xs = (np.arange(fw, dtype=np.float32) - fw * 0.5)[None, :]
            max_r = math.hypot(fw * 0.5, fh * 0.5)
            self._dist_norm_cache[key] = (np.sqrt(xs * xs + ys * ys) / max(max_r, 1.0)).astype(
                np.float32
            )
        return self._dist_norm_cache[key]

    def render_background(
        self,
        frame: np.ndarray,
        state: JutsuState,
        tracking: TrackingFrame,
        now: float,
    ) -> np.ndarray:
        if state.domain_alpha <= 0.01:
            return frame

        a = float(np.clip(state.domain_alpha, 0.0, 1.0))
        fh, fw = frame.shape[:2]
        cx, cy = fw // 2, fh // 2

        # 1. Start from Infinite Void black-hole + ink-splatter canvas
        void_bg = self._get_infinite_void_canvas(fw, fh).copy()

        # Subtle animated accretion swirl arcs & drifting cosmic stars around the black hole
        glow_half = np.zeros((max(1, fh // 2), max(1, fw // 2), 3), dtype=np.uint8)
        hcx, hcy = fw // 4, fh // 4
        r_hole_h = int(min(fw, fh) * 0.095)

        for ang_off, rad_mult, col in (
            (0.0, 1.48, (255, 200, 110)),
            (115.0, 1.62, (165, 225, 255)),
            (230.0, 1.38, (255, 240, 225)),
        ):
            cv2.ellipse(
                glow_half,
                (hcx, hcy),
                (int(r_hole_h * rad_mult), int(r_hole_h * rad_mult * 0.92)),
                (now * 36.0 + ang_off) % 360.0,
                0,
                210,
                col,
                2,
                cv2.LINE_AA,
            )

        max_r_h = max(fw, fh) * 0.38
        for r_frac, ang0, spd, sz in self._stars:
            ang = float(ang0) + now * float(spd)
            rad = float(r_frac) * max_r_h
            x0 = int(round(hcx + rad * math.cos(ang)))
            y0 = int(round(hcy + rad * math.sin(ang)))
            cv2.circle(glow_half, (x0, y0), max(1, int(sz * 0.55)), (255, 225, 175), -1, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(glow_half, (0, 0), sigmaX=4.0)
        anim_full = cv2.resize(cv2.add(glow_half, bloom), (fw, fh), interpolation=cv2.INTER_LINEAR)
        void_bg = cv2.addWeighted(void_bg, 1.0, anim_full, 0.45, 0)

        # 2. Composite segmented person + protected hand silhouettes in front of Infinite Void
        if tracking.person_mask is not None:
            mask_resized = cv2.resize(tracking.person_mask, (fw, fh), interpolation=cv2.INTER_LINEAR)
            fg_mask = np.clip((mask_resized - 0.32) / 0.36, 0.0, 1.0).astype(np.float32)

            # Ensure outstretched hands & crossed Domain fingers stay crisp in foreground
            for hand in tracking.hands:
                pts = np.round(hand.landmarks_px).astype(np.int32)
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(fg_mask, hull, 1.0)
                for tip_i, mcp_i in ((4, 2), (8, 5), (12, 9), (16, 13), (20, 17)):
                    cv2.line(fg_mask, tuple(pts[mcp_i]), tuple(pts[tip_i]), 1.0, 16)

            fg_mask = cv2.GaussianBlur(fg_mask, (9, 9), 0.0)
            fg_m3 = fg_mask[:, :, None]

            # Subtle icy cosmic backlight rim around the user's silhouette
            dilated = cv2.dilate(fg_mask, np.ones((7, 7), np.uint8), iterations=1)
            rim = np.clip(dilated - fg_mask, 0.0, 1.0)[:, :, None]
            rim_rgb = np.array([255.0, 215.0, 145.0], dtype=np.float32)[None, None, :]

            # Slight cool cosmic tint on foreground person to integrate with Infinite Void
            fg_graded = frame.astype(np.float32) * np.array([1.04, 0.98, 0.94], dtype=np.float32)
            void_comp = (
                fg_graded * fg_m3
                + void_bg.astype(np.float32) * (1.0 - fg_m3)
                + rim * rim_rgb * 0.70
            )
            void_comp = np.clip(void_comp, 0, 255).astype(np.uint8)
        else:
            void_comp = cv2.addWeighted(frame, 0.34, void_bg, 0.66, 0)

        # 3. Radial Domain Barrier expansion wipe (0.0 -> 1.0)
        if a >= 0.97:
            return void_comp

        dist_norm = self._get_dist_norm(fw, fh)
        r_front = a * 1.08
        wipe = np.clip((r_front - dist_norm) / 0.14, 0.0, 1.0)[:, :, None]
        out = frame.astype(np.float32) * (1.0 - wipe) + void_comp.astype(np.float32) * wipe
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)

        if 0.02 < a < 0.96:
            r_px = int(round(r_front * math.hypot(fw * 0.5, fh * 0.5)))
            if r_px > 8:
                cv2.circle(out_u8, (cx, cy), r_px, (255, 225, 130), 6, cv2.LINE_AA)
                cv2.circle(out_u8, (cx, cy), r_px, (255, 255, 255), 2, cv2.LINE_AA)

        return out_u8

    def _draw_lightning_bolt(
        self,
        glow_half: np.ndarray,
        core_half: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        color_bgr: tuple[int, int, int],
        jitter: float = 16.0,
        steps: int = 6,
    ) -> None:
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 4.0:
            return
        perp = np.array([-vec[1], vec[0]], dtype=np.float32) / length
        pts = [p0 * 0.5]
        for i in range(1, steps):
            t = i / steps
            disp = float(self._rng.uniform(-jitter, jitter)) * 0.5
            pts.append((p0 + vec * t) * 0.5 + perp * disp)
        pts.append(p1 * 0.5)
        poly = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
        cv2.polylines(glow_half, [poly], False, color_bgr, 3, cv2.LINE_AA)
        cv2.polylines(core_half, [poly], False, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_orb(
        self,
        glow_half: np.ndarray,
        core_half: np.ndarray,
        center_px: np.ndarray,
        radius_px: float,
        color_bgr: tuple[int, int, int],
        now: float,
    ) -> None:
        cx, cy = int(round(center_px[0] * 0.5)), int(round(center_px[1] * 0.5))
        r = max(8, int(round(radius_px * 0.5)))
        cv2.circle(glow_half, (cx, cy), r, color_bgr, 4, cv2.LINE_AA)
        cv2.circle(glow_half, (cx, cy), max(4, int(r * 0.55)), color_bgr, -1, cv2.LINE_AA)
        cv2.circle(core_half, (cx, cy), max(3, int(r * 0.35)), (255, 255, 255), -1, cv2.LINE_AA)
        for angle_off in (0.0, 60.0, 120.0):
            cv2.ellipse(
                glow_half,
                (cx, cy),
                (r, max(3, int(r * 0.38))),
                (now * 160.0 + angle_off) % 360.0,
                0,
                360,
                color_bgr,
                2,
                cv2.LINE_AA,
            )

    def render_foreground(self, frame: np.ndarray, state: JutsuState, now: float) -> np.ndarray:
        has_fg = (
            state.hollow_phase != "NONE"
            or len(state.chidori_hands) > 0
            or len(state.gun_hands) > 0
        )
        if not has_fg:
            return frame

        fh, fw = frame.shape[:2]
        glow_half = np.zeros((max(1, fh // 2), max(1, fw // 2), 3), dtype=np.uint8)
        core_half = np.zeros_like(glow_half)

        # 1. Hollow Purple (Blue + Red Orbs / Fused Lightning)
        if state.hollow_phase == "CHARGING" and state.hollow_blue_px is not None and state.hollow_red_px is not None:
            self._draw_orb(glow_half, core_half, state.hollow_blue_px, 46.0, (255, 165, 25), now)
            self._draw_orb(glow_half, core_half, state.hollow_red_px, 46.0, (55, 45, 255), now)
            self._draw_lightning_bolt(
                glow_half,
                core_half,
                state.hollow_blue_px,
                state.hollow_red_px,
                (255, 110, 220),
                jitter=20.0,
                steps=8,
            )
        elif state.hollow_phase == "FUSED" and state.hollow_merge_px is not None:
            for _ in range(4):
                ang0 = float(self._rng.uniform(0.0, 2.0 * math.pi))
                ang1 = ang0 + float(self._rng.uniform(0.8, 1.8))
                r = float(self._rng.uniform(95.0, 175.0))
                p0 = state.hollow_merge_px + np.array([math.cos(ang0) * r, math.sin(ang0) * r], dtype=np.float32)
                p1 = state.hollow_merge_px + np.array([math.cos(ang1) * r, math.sin(ang1) * r], dtype=np.float32)
                self._draw_lightning_bolt(
                    glow_half, core_half, p0, p1, (255, 95, 230), jitter=18.0, steps=6
                )

        # 2. Chidori Fractal Lightning
        for hand in state.chidori_hands:
            palm = hand.palm_center_px
            pc = (int(round(palm[0] * 0.5)), int(round(palm[1] * 0.5)))
            pulse_r = int(17 + 4 * math.sin(now * 24.0))
            cv2.circle(glow_half, pc, pulse_r, (255, 225, 70), -1, cv2.LINE_AA)
            cv2.circle(core_half, pc, 9, (255, 255, 255), -1, cv2.LINE_AA)
            tips = [hand.landmarks_px[i] for i in (4, 8, 12, 16, 20)]
            for tip in tips:
                self._draw_lightning_bolt(glow_half, core_half, palm, tip, (255, 230, 80), jitter=16.0, steps=5)
                if self._rng.random() < 0.65:
                    ang_s = float(self._rng.uniform(0.0, 2.0 * math.pi))
                    len_s = float(self._rng.uniform(28.0, 62.0))
                    spark_end = tip + np.array([math.cos(ang_s) * len_s, math.sin(ang_s) * len_s], dtype=np.float32)
                    self._draw_lightning_bolt(
                        glow_half, core_half, tip, spark_end, (255, 245, 160), jitter=12.0, steps=4
                    )
            for i in range(len(tips) - 1):
                if self._rng.random() < 0.80:
                    self._draw_lightning_bolt(
                        glow_half, core_half, tips[i], tips[i + 1], (255, 245, 140), jitter=12.0, steps=4
                    )

        # 3. Finger Gun Aiming Reticle
        for hand, aim_dir in state.gun_hands:
            tip = hand.landmarks_px[8]
            tx, ty = int(round(tip[0] * 0.5)), int(round(tip[1] * 0.5))
            ret_col = (0, 215, 255)
            cv2.circle(glow_half, (tx, ty), 13, ret_col, 2, cv2.LINE_AA)
            cv2.circle(core_half, (tx, ty), 5, (255, 255, 255), 1, cv2.LINE_AA)
            ahead = tip + aim_dir * 45.0
            cv2.line(
                glow_half,
                (tx, ty),
                (int(round(ahead[0] * 0.5)), int(round(ahead[1] * 0.5))),
                ret_col,
                2,
                cv2.LINE_AA,
            )

        bloom = cv2.GaussianBlur(glow_half, (0, 0), sigmaX=4.5)
        full_fg = cv2.resize(cv2.add(bloom, core_half), (fw, fh), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(frame, 1.0, full_fg, 0.95, 0)
