"""Interactive particle bursts, shatter FX, shockwave rings, hand aura trails, and screen shake."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

import config
from src.tracker import TrackingFrame


class ScreenShake:
    """Decaying micro screen-shake using fast warpAffine."""

    def __init__(self) -> None:
        self._amp = 0.0
        self._dur = 0.2
        self._time_left = 0.0
        self._rng = np.random.default_rng(99)

    def trigger(self, intensity_px: float, duration_sec: float = 0.18) -> None:
        if intensity_px >= self._amp or self._time_left <= 0.0:
            self._amp = float(intensity_px)
            self._dur = max(float(duration_sec), 1e-3)
            self._time_left = self._dur

    def apply(self, frame: np.ndarray, dt: float) -> np.ndarray:
        if self._time_left <= 0.0 or self._amp <= 0.4:
            self._time_left = 0.0
            return frame

        ratio = self._time_left / self._dur
        curr_amp = self._amp * (ratio * ratio)
        self._time_left = max(0.0, self._time_left - dt)
        if curr_amp <= 0.4:
            return frame

        dx = float(self._rng.uniform(-curr_amp, curr_amp))
        dy = float(self._rng.uniform(-curr_amp, curr_amp))
        fh, fw = frame.shape[:2]
        mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        return cv2.warpAffine(frame, mat, (fw, fh), borderMode=cv2.BORDER_REPLICATE)


@dataclass
class _Shockwave:
    cx: float
    cy: float
    r_max: float
    age: float
    dur: float
    color_bgr: tuple[int, int, int]
    thickness: int


@dataclass
class _EnergyBolt:
    p0: np.ndarray
    dir_vec: np.ndarray
    speed: float
    age: float
    dur: float
    color_bgr: tuple[int, int, int]


class ParticleSystem:
    """Vectorized 2D particle, shockwave, laser-bolt, and hand-aura-trail engine."""

    MAX_PARTICLES = 320

    def __init__(self) -> None:
        self._rng = np.random.default_rng(123)
        self._pos = np.zeros((0, 2), dtype=np.float32)
        self._vel = np.zeros((0, 2), dtype=np.float32)
        self._age = np.zeros((0,), dtype=np.float32)
        self._life = np.zeros((0,), dtype=np.float32)
        self._size = np.zeros((0,), dtype=np.float32)
        self._col = np.zeros((0, 3), dtype=np.float32)

        self._shockwaves: list[_Shockwave] = []
        self._bolts: list[_EnergyBolt] = []
        self._trails: dict[str, deque[tuple[float, np.ndarray]]] = {
            "real_left": deque(maxlen=config.HAND_TRAIL_LENGTH),
            "real_right": deque(maxlen=config.HAND_TRAIL_LENGTH),
        }

    def _append_particles(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        life: np.ndarray,
        size: np.ndarray,
        col: np.ndarray,
    ) -> None:
        if len(pos) == 0:
            return
        if len(self._pos) == 0:
            self._pos = pos
            self._vel = vel
            self._age = np.zeros(len(pos), dtype=np.float32)
            self._life = life
            self._size = size
            self._col = col
        else:
            self._pos = np.concatenate([self._pos, pos], axis=0)
            self._vel = np.concatenate([self._vel, vel], axis=0)
            self._age = np.concatenate([self._age, np.zeros(len(pos), dtype=np.float32)], axis=0)
            self._life = np.concatenate([self._life, life], axis=0)
            self._size = np.concatenate([self._size, size], axis=0)
            self._col = np.concatenate([self._col, col], axis=0)

        if len(self._pos) > self.MAX_PARTICLES:
            cut = len(self._pos) - self.MAX_PARTICLES
            self._pos = self._pos[cut:]
            self._vel = self._vel[cut:]
            self._age = self._age[cut:]
            self._life = self._life[cut:]
            self._size = self._size[cut:]
            self._col = self._col[cut:]

    def spawn_burst(
        self,
        center_px: tuple[float, float] | np.ndarray,
        colors_bgr: list[tuple[int, int, int]],
        count: int = 85,
        speed_range: tuple[float, float] = (140.0, 560.0),
    ) -> None:
        cx, cy = float(center_px[0]), float(center_px[1])
        angles = self._rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        speeds = self._rng.uniform(speed_range[0], speed_range[1], count).astype(np.float32)
        pos = np.tile(np.array([cx, cy], dtype=np.float32), (count, 1))
        pos += self._rng.normal(0.0, 8.0, (count, 2)).astype(np.float32)
        vel = np.stack([np.cos(angles) * speeds, np.sin(angles) * speeds], axis=1)
        life = self._rng.uniform(0.32, 0.72, count).astype(np.float32)
        size = self._rng.uniform(2.5, 6.0, count).astype(np.float32)
        palette = np.array(colors_bgr, dtype=np.float32)
        col = palette[self._rng.integers(0, len(palette), count)]
        self._append_particles(pos, vel, life, size, col)

    def spawn_shatter(
        self,
        points_2d: np.ndarray,
        swipe_dir_x: float,
        colors_bgr: list[tuple[int, int, int]],
        count: int = 110,
    ) -> None:
        if len(points_2d) == 0:
            return
        idx = self._rng.integers(0, len(points_2d), count)
        pos = points_2d[idx].astype(np.float32)
        center = np.mean(points_2d, axis=0)
        outward = pos - center
        norms = np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1.0)
        outward /= norms

        speeds = self._rng.uniform(160.0, 480.0, (count, 1)).astype(np.float32)
        vel = outward * speeds
        vel[:, 0] += swipe_dir_x * 260.0
        vel += self._rng.normal(0.0, 70.0, (count, 2)).astype(np.float32)

        life = self._rng.uniform(0.35, 0.78, count).astype(np.float32)
        size = self._rng.uniform(2.5, 6.5, count).astype(np.float32)
        palette = np.array(colors_bgr, dtype=np.float32)
        col = palette[self._rng.integers(0, len(palette), count)]
        self._append_particles(pos, vel, life, size, col)

        self.spawn_shockwave(
            (float(center[0]), float(center[1])),
            max_radius=220.0,
            color_bgr=colors_bgr[0],
            duration=0.38,
            thickness=3,
        )

    def spawn_shockwave(
        self,
        center_px: tuple[float, float] | np.ndarray,
        max_radius: float,
        color_bgr: tuple[int, int, int],
        duration: float = 0.45,
        thickness: int = 4,
    ) -> None:
        self._shockwaves.append(
            _Shockwave(
                cx=float(center_px[0]),
                cy=float(center_px[1]),
                r_max=float(max_radius),
                age=0.0,
                dur=float(duration),
                color_bgr=color_bgr,
                thickness=thickness,
            )
        )

    def spawn_bang_shot(
        self,
        origin_px: np.ndarray,
        dir_vec: np.ndarray,
        color_bgr: tuple[int, int, int],
    ) -> None:
        d = dir_vec.astype(np.float32)
        d /= max(float(np.linalg.norm(d)), 1e-4)
        self._bolts.append(
            _EnergyBolt(
                p0=origin_px.astype(np.float32).copy(),
                dir_vec=d,
                speed=2400.0,
                age=0.0,
                dur=0.28,
                color_bgr=color_bgr,
            )
        )
        # Forward muzzle cone sparks
        count = 45
        base_ang = math.atan2(float(d[1]), float(d[0]))
        angs = base_ang + self._rng.uniform(-0.42, 0.42, count).astype(np.float32)
        spds = self._rng.uniform(240.0, 780.0, count).astype(np.float32)
        pos = np.tile(origin_px.astype(np.float32), (count, 1))
        vel = np.stack([np.cos(angs) * spds, np.sin(angs) * spds], axis=1)
        life = self._rng.uniform(0.16, 0.36, count).astype(np.float32)
        size = self._rng.uniform(2.0, 5.0, count).astype(np.float32)
        palette = np.array([color_bgr, (255, 255, 255), (0, 220, 255)], dtype=np.float32)
        col = palette[self._rng.integers(0, len(palette), count)]
        self._append_particles(pos, vel, life, size, col)
        self.spawn_shockwave(origin_px, max_radius=130.0, color_bgr=color_bgr, duration=0.26, thickness=3)

    def update_and_render(
        self,
        frame: np.ndarray,
        tracking: TrackingFrame,
        dt: float,
        trail_colors_lr: tuple[tuple[int, int, int], tuple[int, int, int]],
    ) -> np.ndarray:
        now = tracking.timestamp
        fh, fw = frame.shape[:2]

        # Update hand trails
        seen_ids = set()
        for hand in tracking.hands:
            seen_ids.add(hand.hand_id)
            self._trails[hand.hand_id].append((now, hand.palm_center_px.copy()))
        for hid in ("real_left", "real_right"):
            dq = self._trails[hid]
            while dq and (now - dq[0][0]) > 0.24:
                dq.popleft()
            if hid not in seen_ids and dq and (now - dq[-1][0]) > 0.14:
                dq.clear()

        # Update particles
        if len(self._pos) > 0:
            self._age += dt
            alive = self._age < self._life
            self._pos = self._pos[alive]
            self._vel = self._vel[alive]
            self._age = self._age[alive]
            self._life = self._life[alive]
            self._size = self._size[alive]
            self._col = self._col[alive]

            if len(self._pos) > 0:
                drag = math.exp(-3.2 * dt)
                self._vel *= drag
                self._vel[:, 1] += 210.0 * dt
                self._pos += self._vel * dt

        # Update shockwaves & laser bolts
        next_waves: list[_Shockwave] = []
        for sw in self._shockwaves:
            sw.age += dt
            if sw.age < sw.dur:
                next_waves.append(sw)
        self._shockwaves = next_waves

        next_bolts: list[_EnergyBolt] = []
        for b in self._bolts:
            b.age += dt
            if b.age < b.dur:
                next_bolts.append(b)
        self._bolts = next_bolts

        has_trails = any(
            len(self._trails[hid]) >= 3
            and (
                float(np.linalg.norm(self._trails[hid][-1][1] - self._trails[hid][0][1]))
                / max(self._trails[hid][-1][0] - self._trails[hid][0][0], 1e-3)
            )
            >= config.HAND_TRAIL_MIN_SPEED_PX
            for hid in ("real_left", "real_right")
        )
        if not has_trails and len(self._pos) == 0 and not self._shockwaves and not self._bolts:
            return frame

        glow_half = np.zeros((max(1, fh // 2), max(1, fw // 2), 3), dtype=np.uint8)
        core_half = np.zeros_like(glow_half)

        # Render hand aura motion ribbons
        for hid, col in (("real_left", trail_colors_lr[0]), ("real_right", trail_colors_lr[1])):
            dq = self._trails[hid]
            if len(dq) < 3:
                continue
            dt_tr = max(dq[-1][0] - dq[0][0], 1e-3)
            speed = float(np.linalg.norm(dq[-1][1] - dq[0][1])) / dt_tr
            if speed < config.HAND_TRAIL_MIN_SPEED_PX:
                continue
            strength = float(np.clip((speed - config.HAND_TRAIL_MIN_SPEED_PX) / 600.0, 0.2, 1.0))
            pts = [item[1] * 0.5 for item in dq]
            n_seg = len(pts) - 1
            for i in range(n_seg):
                frac = (i + 1) / n_seg
                p_a = (int(round(pts[i][0])), int(round(pts[i][1])))
                p_b = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))
                sc = tuple(int(c * frac * strength) for c in col)
                wc = tuple(int(255 * frac * strength) for _ in range(3))
                cv2.line(glow_half, p_a, p_b, sc, max(1, int(6 * frac)), cv2.LINE_AA)
                cv2.line(core_half, p_a, p_b, wc, max(1, int(2 * frac)), cv2.LINE_AA)

        # Render shockwaves
        for sw in self._shockwaves:
            p = sw.age / max(sw.dur, 1e-4)
            fade = max(0.0, 1.0 - p)
            rad = max(2, int(round(sw.r_max * (1.0 - (1.0 - p) ** 2) * 0.5)))
            cx, cy = int(round(sw.cx * 0.5)), int(round(sw.cy * 0.5))
            gc = tuple(int(v * fade) for v in sw.color_bgr)
            wc = tuple(int(255 * fade * 0.85) for _ in range(3))
            cv2.circle(glow_half, (cx, cy), rad, gc, max(1, sw.thickness), cv2.LINE_AA)
            cv2.circle(core_half, (cx, cy), rad, wc, 1, cv2.LINE_AA)

        # Render energy bolts ("BANG!")
        for b in self._bolts:
            p = b.age / max(b.dur, 1e-4)
            fade = max(0.0, 1.0 - p)
            head = b.p0 + b.dir_vec * (b.speed * b.age)
            tail = b.p0 + b.dir_vec * max(0.0, b.speed * b.age - 180.0)
            pa = (int(round(tail[0] * 0.5)), int(round(tail[1] * 0.5)))
            pb = (int(round(head[0] * 0.5)), int(round(head[1] * 0.5)))
            gc = tuple(int(v * fade) for v in b.color_bgr)
            wc = tuple(int(255 * fade) for _ in range(3))
            cv2.line(glow_half, pa, pb, gc, 7, cv2.LINE_AA)
            cv2.line(core_half, pa, pb, wc, 3, cv2.LINE_AA)

        # Render particles
        if len(self._pos) > 0:
            fade_arr = np.clip(1.0 - (self._age / self._life), 0.0, 1.0)
            px_half = np.round(self._pos * 0.5).astype(np.int32)
            for i in range(len(px_half)):
                x, y = int(px_half[i, 0]), int(px_half[i, 1])
                f = float(fade_arr[i])
                r = max(1, int(round(self._size[i] * 0.5 * (0.4 + 0.6 * f))))
                gc = (
                    int(self._col[i, 0] * f),
                    int(self._col[i, 1] * f),
                    int(self._col[i, 2] * f),
                )
                wc = (int(255 * f), int(255 * f), int(255 * f))
                cv2.circle(glow_half, (x, y), r + 1, gc, -1, cv2.LINE_AA)
                cv2.circle(core_half, (x, y), max(1, r // 2), wc, -1, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(glow_half, (0, 0), sigmaX=4.5)
        fx_full = cv2.resize(cv2.add(bloom, core_half), (fw, fh), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(frame, 1.0, fx_full, 0.95, 0)
