"""MediaPipe 1.2 Tasks hand & pose tracker with async LIVE_STREAM mode and finger geometry."""

from __future__ import annotations

import math
import threading
import time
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
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool
    im_tip_dist_norm: float
    im_v_angle_deg: float
    im_crossed: bool
    claw_finger_count: int
    thumb_out_ratio: float
    thumb_to_index_pip_ratio: float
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
    person_mask: Optional[np.ndarray] = None


class MediaPipeTracker:
    """Wraps MediaPipe HandLandmarker + PoseLandmarker in async LIVE_STREAM or sync VIDEO mode."""

    def __init__(self) -> None:
        self._async = bool(config.USE_ASYNC_TRACKER)
        self._lock = threading.Lock()
        self._latest_raw_hands: list[tuple[np.ndarray, str, float]] = []
        self._latest_hand_result_t = -10.0
        self._hand_busy = False
        self._hand_dispatch_t = -10.0

        self._latest_pose_raw: Optional[list[object]] = None
        self._latest_pose_mask: Optional[np.ndarray] = None
        self._smooth_person_mask: Optional[np.ndarray] = None
        self._pose_busy = False
        self._pose_dispatch_t = -10.0

        self._last_ts_ms = -1
        self._frame_idx = 0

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

        if self._async:
            hand_opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_hands=2,
                min_hand_detection_confidence=config.HAND_MIN_DETECTION_CONF,
                min_hand_presence_confidence=config.HAND_MIN_PRESENCE_CONF,
                min_tracking_confidence=config.HAND_MIN_TRACKING_CONF,
                result_callback=self._on_hand_result,
            )
            pose_opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH)),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_poses=1,
                min_pose_detection_confidence=config.POSE_MIN_DETECTION_CONF,
                min_pose_presence_confidence=config.POSE_MIN_PRESENCE_CONF,
                min_tracking_confidence=config.POSE_MIN_TRACKING_CONF,
                output_segmentation_masks=True,
                result_callback=self._on_pose_result,
            )
        else:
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
                output_segmentation_masks=True,
            )

        self._hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)
        self._pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)

    @staticmethod
    def _parse_hand_result(hand_res: vision.HandLandmarkerResult) -> list[tuple[np.ndarray, str, float]]:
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
        return raw_hands

    def _on_hand_result(
        self,
        result: vision.HandLandmarkerResult,
        _output_image: mp.Image,
        _timestamp_ms: int,
    ) -> None:
        parsed = self._parse_hand_result(result)
        now = time.perf_counter()
        with self._lock:
            self._latest_raw_hands = parsed
            self._latest_hand_result_t = now
            self._hand_busy = False

    def _on_pose_result(
        self,
        result: vision.PoseLandmarkerResult,
        _output_image: mp.Image,
        _timestamp_ms: int,
    ) -> None:
        lm = result.pose_landmarks[0] if result.pose_landmarks else None
        mask = None
        if result.segmentation_masks:
            raw_m = np.squeeze(result.segmentation_masks[0].numpy_view()).astype(np.float32)
            if raw_m.ndim == 2:
                mask = raw_m.copy()
        with self._lock:
            self._latest_pose_raw = lm
            if mask is not None:
                self._latest_pose_mask = mask
            elif lm is None:
                self._latest_pose_mask = None
            self._pose_busy = False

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

    def _extract_pose_from_landmarks(self, lm: Optional[list[object]], now: float) -> PoseAnchor:
        if not lm:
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

            if pose.real_left_wrist_norm is not None and pose.real_right_wrist_norm is not None:
                d_l = float(np.linalg.norm(wrist - pose.real_left_wrist_norm))
                d_r = float(np.linalg.norm(wrist - pose.real_right_wrist_norm))
                if min(d_l, d_r) < 0.30 and abs(d_l - d_r) > 0.03:
                    return [("real_left" if d_l <= d_r else "real_right", pts, score)]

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

            if mp_label == "Right":
                return [("real_left", pts, score)]
            if mp_label == "Left":
                return [("real_right", pts, score)]
            hid = "real_left" if wrist[0] < pose.torso_mid_x else "real_right"
            return [(hid, pts, score)]

        (pts0, _lbl0, sc0), (pts1, _lbl1, sc1) = raw_hands[0], raw_hands[1]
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

        if w0[0] <= w1[0]:
            return [("real_left", pts0, sc0), ("real_right", pts1, sc1)]
        return [("real_right", pts0, sc0), ("real_left", pts1, sc1)]

    @staticmethod
    def _compute_finger_geometry(
        pts_px: np.ndarray, pts_norm: np.ndarray, palm_scale_px: float
    ) -> dict[str, object]:
        wrist = pts_px[0]
        scale = max(palm_scale_px, 1e-4)

        def is_ext(tip_i: int, pip_i: int, mult: float) -> bool:
            return float(np.linalg.norm(pts_px[tip_i] - wrist)) > mult * float(
                np.linalg.norm(pts_px[pip_i] - wrist)
            )

        idx_ext = is_ext(8, 6, 1.22)
        mid_ext = is_ext(12, 10, 1.22)
        ring_ext = is_ext(16, 14, 1.18)
        pinky_ext = is_ext(20, 18, 1.18)

        other_ext = int(mid_ext) + int(ring_ext) + int(pinky_ext)
        d_idx_tip = float(np.linalg.norm(pts_px[8] - wrist))
        d_idx_pip = float(np.linalg.norm(pts_px[6] - wrist))
        index_curled = d_idx_tip < 1.08 * d_idx_pip

        # Index vs Middle angle & crossed check (Domain Expansion vs Peace Sign)
        im_tip_dist_norm = float(np.linalg.norm(pts_px[8] - pts_px[12])) / scale
        v_idx = pts_px[8] - pts_px[5]
        v_mid = pts_px[12] - pts_px[9]
        n_idx = float(np.linalg.norm(v_idx))
        n_mid = float(np.linalg.norm(v_mid))
        if n_idx > 1e-4 and n_mid > 1e-4:
            cos_a = float(np.clip(np.dot(v_idx, v_mid) / (n_idx * n_mid), -1.0, 1.0))
            im_v_angle_deg = math.degrees(math.acos(cos_a))
        else:
            im_v_angle_deg = 0.0

        base_vec = pts_px[9] - pts_px[5]
        tip_vec = pts_px[12] - pts_px[8]
        nb = float(np.linalg.norm(base_vec))
        nt = float(np.linalg.norm(tip_vec))
        if nb > 1e-4 and nt > 1e-4:
            im_crossed = float(np.dot(base_vec, tip_vec)) <= 0.08 * nb * nt
        else:
            im_crossed = False

        # Claw finger count (Chidori ⚡): supports front-facing 3D curl toward camera!
        claw_count = 0
        for mcp_i, pip_i, tip_i in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            d_tip = float(np.linalg.norm(pts_px[tip_i] - wrist))
            d_pip = float(np.linalg.norm(pts_px[pip_i] - wrist))
            d_mcp = float(np.linalg.norm(pts_px[mcp_i] - wrist))
            tip_outside_palm = d_tip > 1.02 * d_mcp
            reach_2d = d_tip / max(d_pip, 1e-4)

            va3 = pts_norm[pip_i] - pts_norm[mcp_i]
            vb3 = pts_norm[tip_i] - pts_norm[pip_i]
            na3 = float(np.linalg.norm(va3))
            nb3 = float(np.linalg.norm(vb3))
            if na3 > 1e-4 and nb3 > 1e-4:
                cos_b3 = float(np.clip(np.dot(va3, vb3) / (na3 * nb3), -1.0, 1.0))
                bend_3d_deg = math.degrees(math.acos(cos_b3))
            else:
                bend_3d_deg = 0.0

            if tip_outside_palm and reach_2d < 1.12 and bend_3d_deg > 24.0:
                claw_count += 1

        thumb_out_ratio = float(np.linalg.norm(pts_px[4] - pts_px[5])) / scale
        thumb_to_index_pip_ratio = float(np.linalg.norm(pts_px[4] - pts_px[6])) / scale

        return {
            "other_ext": other_ext,
            "index_curled": index_curled,
            "index_extended": idx_ext,
            "middle_extended": mid_ext,
            "ring_extended": ring_ext,
            "pinky_extended": pinky_ext,
            "im_tip_dist_norm": im_tip_dist_norm,
            "im_v_angle_deg": im_v_angle_deg,
            "im_crossed": im_crossed,
            "claw_count": claw_count,
            "thumb_out_ratio": thumb_out_ratio,
            "thumb_pip_ratio": thumb_to_index_pip_ratio,
        }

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

        if self._async:
            with self._lock:
                if self._hand_busy and (now - self._hand_dispatch_t) > 0.15:
                    self._hand_busy = False
                should_hand = not self._hand_busy
                if should_hand:
                    self._hand_busy = True
                    self._hand_dispatch_t = now

                if self._pose_busy and (now - self._pose_dispatch_t) > 0.20:
                    self._pose_busy = False
                stale_hands = (now - self._latest_hand_result_t) > 0.25
                no_hands_cached = stale_hands or (len(self._latest_raw_hands) == 0)
                should_pose = (not self._pose_busy) and (
                    (self._frame_idx % config.POSE_RUN_EVERY_N_FRAMES == 0)
                    or (not self._last_pose.pose_detected)
                    or no_hands_cached
                )
                if should_pose:
                    self._pose_busy = True
                    self._pose_dispatch_t = now

            if should_hand:
                self._hand_landmarker.detect_async(mp_image, ts_ms)
            if should_pose:
                self._pose_landmarker.detect_async(mp_image, ts_ms)

            with self._lock:
                raw_hands = (
                    []
                    if (now - self._latest_hand_result_t) > 0.25
                    else list(self._latest_raw_hands)
                )
                pose_lm = self._latest_pose_raw
                raw_mask = self._latest_pose_mask

            self._last_pose = self._extract_pose_from_landmarks(pose_lm, now)
            pose = self._last_pose
        else:
            hand_res = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
            raw_hands = self._parse_hand_result(hand_res)
            run_pose = (
                (self._frame_idx % config.POSE_RUN_EVERY_N_FRAMES == 0)
                or (not self._last_pose.pose_detected)
                or (len(raw_hands) == 0)
            )
            if run_pose:
                pose_res = self._pose_landmarker.detect_for_video(mp_image, ts_ms)
                pose_lm = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
                self._last_pose = self._extract_pose_from_landmarks(pose_lm, now)
                if pose_res.segmentation_masks:
                    m = np.squeeze(pose_res.segmentation_masks[0].numpy_view()).astype(np.float32)
                    self._latest_pose_mask = m.copy() if m.ndim == 2 else None
                elif pose_lm is None:
                    self._latest_pose_mask = None
            raw_mask = self._latest_pose_mask
            pose = self._last_pose

        if raw_mask is not None and pose.pose_detected:
            if (
                self._smooth_person_mask is None
                or self._smooth_person_mask.shape != raw_mask.shape
            ):
                self._smooth_person_mask = raw_mask.copy()
            else:
                self._smooth_person_mask = (
                    0.55 * self._smooth_person_mask + 0.45 * raw_mask
                ).astype(np.float32)
            person_mask = self._smooth_person_mask
        else:
            self._smooth_person_mask = None
            person_mask = None

        self._frame_idx += 1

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
            geom = self._compute_finger_geometry(pts_px, smoothed_norm, palm_scale_px)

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
                    other_fingers_extended=int(geom["other_ext"]),
                    index_curled=bool(geom["index_curled"]),
                    index_extended=bool(geom["index_extended"]),
                    middle_extended=bool(geom["middle_extended"]),
                    ring_extended=bool(geom["ring_extended"]),
                    pinky_extended=bool(geom["pinky_extended"]),
                    im_tip_dist_norm=float(geom["im_tip_dist_norm"]),
                    im_v_angle_deg=float(geom["im_v_angle_deg"]),
                    im_crossed=bool(geom["im_crossed"]),
                    claw_finger_count=int(geom["claw_count"]),
                    thumb_out_ratio=float(geom["thumb_out_ratio"]),
                    thumb_to_index_pip_ratio=float(geom["thumb_pip_ratio"]),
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
            person_mask=person_mask,
        )

    def close(self) -> None:
        self._hand_landmarker.close()
        self._pose_landmarker.close()
