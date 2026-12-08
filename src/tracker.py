"""MediaPipe 1.2 Tasks hand & pose tracker with mirror-safe handedness and One-Euro smoothing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config

PALM_LANDMARK_INDICES = (0, 5, 9, 13, 17)


class OneEuroFilter:
    """Vectorized One-Euro Filter for low-jitter, low-lag landmark smoothing."""

    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.08, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self._t_prev is None or self._x_prev is None or self._dx_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr)
            self._t_prev = t
            return x_arr.astype(np.float32)

        dt = t - self._t_prev
        if dt <= 1e-5:
            return self._x_prev.astype(np.float32)

        dx = (x_arr - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x_arr + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat.astype(np.float32)


@dataclass
class TrackedHand:
    hand_id: str  # "real_left" or "real_right"
    landmarks_norm: np.ndarray  # (21, 3)
    landmarks_px: np.ndarray    # (21, 2)
    raw_palm_norm: np.ndarray   # (2,) unfiltered palm center for zero-lag swipe detection
    palm_center_norm: np.ndarray  # (3,)
    palm_center_px: np.ndarray    # (2,)
    pinch_point_px: np.ndarray    # (2,)
    palm_scale_px: float
    pinch_ratio: float
    other_fingers_extended: int
    index_curled: bool
    score: float


@dataclass
class PoseAnchor:
    torso_mid_x: float
    shoulder_width: float
    shoulder_y: float
    real_left_wrist_norm: Optional[np.ndarray]
    real_right_wrist_norm: Optional[np.ndarray]
    real_left_palm_norm: Optional[np.ndarray]
    real_right_palm_norm: Optional[np.ndarray]
    pose_detected: bool


@dataclass
class TrackingFrame:
    timestamp: float
    frame_w: int
    frame_h: int
    hands: list[TrackedHand]
    pose: PoseAnchor


class MediaPipeTracker:
    """Wraps MediaPipe HandLandmarker + PoseLandmarker in VIDEO mode."""

    def __init__(self) -> None:
        hand_opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=config.HAND_MIN_DETECTION_CONF,
            min_hand_presence_confidence=config.HAND_MIN_PRESENCE_CONF,
            min_tracking_confidence=config.HAND_MIN_TRACKING_CONF,
        )
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=config.POSE_MIN_DETECTION_CONF,
            min_pose_presence_confidence=config.POSE_MIN_PRESENCE_CONF,
            min_tracking_confidence=config.POSE_MIN_TRACKING_CONF,
        )
        self._hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)
        self._pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)
        self._last_ts_ms = -1

        self._hand_filters = {
            "real_left": OneEuroFilter(
                config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA, config.ONE_EURO_D_CUTOFF
            ),
            "real_right": OneEuroFilter(
                config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA, config.ONE_EURO_D_CUTOFF
            ),
        }
        self._pose_palm_filters = {
            "real_left": OneEuroFilter(2.2, 0.08, 1.0),
            "real_right": OneEuroFilter(2.2, 0.08, 1.0),
        }
        self._last_hand_seen = {"real_left": -10.0, "real_right": -10.0}
        self._last_pose_palm_seen = {"real_left": -10.0, "real_right": -10.0}
        self._last_wrist_norm: dict[str, Optional[np.ndarray]] = {
            "real_left": None,
            "real_right": None,
        }
        self._last_wrist_time = {"real_left": -10.0, "real_right": -10.0}

        self._torso_mid_x = 0.5
        self._shoulder_width = 0.28
        self._shoulder_y = 0.52
        self._frame_idx = 0
        self._last_pose = PoseAnchor(
            torso_mid_x=self._torso_mid_x,
            shoulder_width=self._shoulder_width,
            shoulder_y=self._shoulder_y,
            real_left_wrist_norm=None,
            real_right_wrist_norm=None,
            real_left_palm_norm=None,
            real_right_palm_norm=None,
            pose_detected=False,
        )

    def _next_timestamp_ms(self, now: float) -> int:
        ts_ms = int(round(now * 1000.0))
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    @staticmethod
    def _pose_arm_palm(lm: list[object], indices: tuple[int, int, int]) -> Optional[np.ndarray]:
        pts = [
            np.array([lm[i].x, lm[i].y], dtype=np.float32)
            for i in indices
            if getattr(lm[i], "visibility", 1.0) > 0.25
        ]
        if not pts:
            return None
        return np.mean(pts, axis=0).astype(np.float32)

    def _extract_pose(self, pose_result: vision.PoseLandmarkerResult, now: float) -> PoseAnchor:
        if not pose_result.pose_landmarks:
            return PoseAnchor(
                torso_mid_x=self._torso_mid_x,
                shoulder_width=self._shoulder_width,
                shoulder_y=self._shoulder_y,
                real_left_wrist_norm=None,
                real_right_wrist_norm=None,
                real_left_palm_norm=None,
                real_right_palm_norm=None,
                pose_detected=False,
            )

        lm = pose_result.pose_landmarks[0]
        # On a horizontally mirrored webcam image, the shoulder with smaller X
        # is on the screen-left (user's anatomical left when facing camera).
        sh_11, sh_12 = lm[11], lm[12]

        if sh_11.x <= sh_12.x:
            left_sh, right_sh = sh_11, sh_12
            left_arm_idx = (15, 17, 19)
            right_arm_idx = (16, 18, 20)
        else:
            left_sh, right_sh = sh_12, sh_11
            left_arm_idx = (16, 18, 20)
            right_arm_idx = (15, 17, 19)

        left_wr = lm[left_arm_idx[0]]
        right_wr = lm[right_arm_idx[0]]

        vis_11 = getattr(left_sh, "visibility", 1.0)
        vis_12 = getattr(right_sh, "visibility", 1.0)
        if vis_11 > 0.35 and vis_12 > 0.35:
            raw_mid = 0.5 * (left_sh.x + right_sh.x)
            raw_w = float(np.clip(abs(right_sh.x - left_sh.x), 0.12, 0.70))
            raw_y = 0.5 * (left_sh.y + right_sh.y)
            alpha = 0.25
            self._torso_mid_x = (1.0 - alpha) * self._torso_mid_x + alpha * raw_mid
            self._shoulder_width = (1.0 - alpha) * self._shoulder_width + alpha * raw_w
            self._shoulder_y = (1.0 - alpha) * self._shoulder_y + alpha * raw_y

        lw = (
            np.array([left_wr.x, left_wr.y], dtype=np.float32)
            if getattr(left_wr, "visibility", 1.0) > 0.25
            else None
        )
        rw = (
            np.array([right_wr.x, right_wr.y], dtype=np.float32)
            if getattr(right_wr, "visibility", 1.0) > 0.25
            else None
        )

        raw_l_palm = self._pose_arm_palm(lm, left_arm_idx)
        raw_r_palm = self._pose_arm_palm(lm, right_arm_idx)

        l_palm = None
        if raw_l_palm is not None:
            if now - self._last_pose_palm_seen["real_left"] > 0.40:
                self._pose_palm_filters["real_left"].reset()
            self._last_pose_palm_seen["real_left"] = now
            l_palm = self._pose_palm_filters["real_left"](raw_l_palm, now)

        r_palm = None
        if raw_r_palm is not None:
            if now - self._last_pose_palm_seen["real_right"] > 0.40:
                self._pose_palm_filters["real_right"].reset()
            self._last_pose_palm_seen["real_right"] = now
            r_palm = self._pose_palm_filters["real_right"](raw_r_palm, now)

        return PoseAnchor(
            torso_mid_x=float(self._torso_mid_x),
            shoulder_width=float(self._shoulder_width),
            shoulder_y=float(self._shoulder_y),
            real_left_wrist_norm=lw,
            real_right_wrist_norm=rw,
            real_left_palm_norm=l_palm,
            real_right_palm_norm=r_palm,
            pose_detected=True,
        )

    def _assign_hand_ids(
        self,
        raw_hands: list[tuple[np.ndarray, str, float]],
        pose: PoseAnchor,
        now: float,
    ) -> list[tuple[str, np.ndarray, float]]:
        """Map detected hands uniquely to 'real_left' or 'real_right' without mid-swipe flips."""
        if not raw_hands:
            return []

        if len(raw_hands) == 1:
            pts, mp_label, score = raw_hands[0]
            wrist = pts[0, :2]

            # 1. Primary: match against anatomical Pose wrists (handles cross-body swipes)
            if pose.real_left_wrist_norm is not None and pose.real_right_wrist_norm is not None:
                d_l = float(np.linalg.norm(wrist - pose.real_left_wrist_norm))
                d_r = float(np.linalg.norm(wrist - pose.real_right_wrist_norm))
                if min(d_l, d_r) < 0.30 and abs(d_l - d_r) > 0.03:
                    return [("real_left" if d_l <= d_r else "real_right", pts, score)]

            # 2. Temporal continuity: keep identity across fast crossing motion
            best_id = None
            best_dist = 0.25
            for cand_id in ("real_left", "real_right"):
                prev_w = self._last_wrist_norm[cand_id]
                if prev_w is not None and (now - self._last_wrist_time[cand_id]) < 0.25:
                    d = float(np.linalg.norm(wrist - prev_w))
                    if d < best_dist:
                        best_dist = d
                        best_id = cand_id
            if best_id is not None:
                return [(best_id, pts, score)]

            # 3. Direct MediaPipe label on mirrored selfie frame (do NOT flip at midline!)
            if mp_label == "Right":
                return [("real_left", pts, score)]
            if mp_label == "Left":
                return [("real_right", pts, score)]
            hid = "real_left" if wrist[0] < pose.torso_mid_x else "real_right"
            return [(hid, pts, score)]

        # Two hands detected: pair cleanly without duplicate IDs
        (pts0, lbl0, sc0), (pts1, lbl1, sc1) = raw_hands[0], raw_hands[1]
        w0, w1 = pts0[0, :2], pts1[0, :2]

        if pose.real_left_wrist_norm is not None and pose.real_right_wrist_norm is not None:
            cost_0L_1R = float(
                np.linalg.norm(w0 - pose.real_left_wrist_norm)
                + np.linalg.norm(w1 - pose.real_right_wrist_norm)
            )
            cost_0R_1L = float(
                np.linalg.norm(w0 - pose.real_right_wrist_norm)
                + np.linalg.norm(w1 - pose.real_left_wrist_norm)
            )
            if abs(cost_0L_1R - cost_0R_1L) > 0.03:
                if cost_0L_1R <= cost_0R_1L:
                    return [("real_left", pts0, sc0), ("real_right", pts1, sc1)]
                return [("real_right", pts0, sc0), ("real_left", pts1, sc1)]

        # Fallback: screen-left wrist -> real_left, screen-right wrist -> real_right
        if w0[0] <= w1[0]:
            return [("real_left", pts0, sc0), ("real_right", pts1, sc1)]
        return [("real_right", pts0, sc0), ("real_left", pts1, sc1)]

    @staticmethod
    def _finger_posture(pts_px: np.ndarray) -> tuple[int, bool]:
        wrist = pts_px[0]
        extended = 0
        for tip_idx, pip_idx in ((12, 10), (16, 14), (20, 18)):
            d_tip = float(np.linalg.norm(pts_px[tip_idx] - wrist))
            d_pip = float(np.linalg.norm(pts_px[pip_idx] - wrist))
            if d_tip > 1.15 * d_pip:
                extended += 1

        d_idx_tip = float(np.linalg.norm(pts_px[8] - wrist))
        d_idx_pip = float(np.linalg.norm(pts_px[6] - wrist))
        index_curled = d_idx_tip < 1.08 * d_idx_pip
        return extended, index_curled

    def process(self, bgr_frame: np.ndarray, now: float) -> TrackingFrame:
        h, w = bgr_frame.shape[:2]
        if w > config.TRACKER_INFER_WIDTH:
            infer_w = config.TRACKER_INFER_WIDTH
            infer_h = max(1, int(round(h * (infer_w / float(w)))))
            infer_bgr = cv2.resize(bgr_frame, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)
        else:
            infer_bgr = bgr_frame

        rgb = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._next_timestamp_ms(now)

        hand_res = self._hand_landmarker.detect_for_video(mp_image, ts_ms)

        raw_hands: list[tuple[np.ndarray, str, float]] = []
        if hand_res.hand_landmarks:
            for idx, lm_list in enumerate(hand_res.hand_landmarks):
                pts = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
                mp_label = ""
                score = 1.0
                if hand_res.handedness and idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                    cat = hand_res.handedness[idx][0]
                    mp_label = cat.category_name or ""
                    score = float(getattr(cat, "score", 1.0))
                raw_hands.append((pts, mp_label, score))

        run_pose = (
            (self._frame_idx % config.POSE_RUN_EVERY_N_FRAMES == 0)
            or (not self._last_pose.pose_detected)
            or (len(raw_hands) == 0)
        )
        self._frame_idx += 1
        if run_pose:
            pose_res = self._pose_landmarker.detect_for_video(mp_image, ts_ms)
            self._last_pose = self._extract_pose(pose_res, now)
        pose = self._last_pose

        assigned = self._assign_hand_ids(raw_hands, pose, now)
        tracked_hands: list[TrackedHand] = []

        for hid, pts_norm, score in assigned:
            if now - self._last_hand_seen[hid] > 0.40:
                self._hand_filters[hid].reset()
            self._last_hand_seen[hid] = now
            self._last_wrist_norm[hid] = pts_norm[0, :2].copy()
            self._last_wrist_time[hid] = now

            raw_palm = np.mean(pts_norm[list(PALM_LANDMARK_INDICES), :2], axis=0).astype(np.float32)
            smoothed_norm = self._hand_filters[hid](pts_norm, now)
            pts_px = np.empty((21, 2), dtype=np.float32)
            pts_px[:, 0] = smoothed_norm[:, 0] * w
            pts_px[:, 1] = smoothed_norm[:, 1] * h

            palm_norm = np.mean(smoothed_norm[list(PALM_LANDMARK_INDICES)], axis=0)
            palm_px = np.array([palm_norm[0] * w, palm_norm[1] * h], dtype=np.float32)

            thumb_tip = pts_px[4]
            index_tip = pts_px[8]
            pinch_pt = 0.5 * (thumb_tip + index_tip)

            palm_scale_px = float(np.linalg.norm(pts_px[0] - pts_px[9]))
            pinch_dist_px = float(np.linalg.norm(thumb_tip - index_tip))
            pinch_ratio = pinch_dist_px / max(palm_scale_px, 1e-4)
            other_ext, idx_curled = self._finger_posture(pts_px)

            tracked_hands.append(
                TrackedHand(
                    hand_id=hid,
                    landmarks_norm=smoothed_norm,
                    landmarks_px=pts_px,
                    raw_palm_norm=raw_palm,
                    palm_center_norm=palm_norm,
                    palm_center_px=palm_px,
                    pinch_point_px=pinch_pt,
                    palm_scale_px=palm_scale_px,
                    pinch_ratio=pinch_ratio,
                    other_fingers_extended=other_ext,
                    index_curled=idx_curled,
                    score=score,
                )
            )

        tracked_hands.sort(key=lambda item: float(item.palm_center_px[0]))
        return TrackingFrame(
            timestamp=now,
            frame_w=w,
            frame_h=h,
            hands=tracked_hands,
            pose=pose,
        )

    def close(self) -> None:
        self._hand_landmarker.close()
        self._pose_landmarker.close()
