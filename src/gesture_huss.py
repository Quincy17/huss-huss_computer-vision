"""Cross-body swipe gesture detector for 'Huss' right-to-left and left-to-right motions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import config
from src.tracker import TrackingFrame


@dataclass
class HussEvent:
    hand_id: str      # "real_right" or "real_left"
    direction: str    # "right_to_left" or "left_to_right"
    start_px: tuple[float, float]
    end_px: tuple[float, float]
    timestamp: float


class HussGestureDetector:
    """Detects rapid cross-body arm swipes with turnaround-peak displacement and rebound re-arm."""

    def __init__(self) -> None:
        self._history: dict[str, deque[tuple[float, float, float, float]]] = {
            "real_right": deque(),
            "real_left": deque(),
        }
        self._armed: dict[str, bool] = {"real_right": True, "real_left": True}
        self._peak_crossed_rel: dict[str, float] = {"real_right": 0.0, "real_left": 0.0}
        self._cooldown_until: dict[str, float] = {"real_right": 0.0, "real_left": 0.0}
        self.last_trigger_time: float = -10.0
        self.debug_info: dict[str, dict[str, float | bool]] = {
            "real_right": {"rel_x": 0.0, "vel_x": 0.0, "armed": True},
            "real_left": {"rel_x": 0.0, "vel_x": 0.0, "armed": True},
        }

    def update(self, frame: TrackingFrame) -> list[HussEvent]:
        now = frame.timestamp
        pose = frame.pose
        w, h = frame.frame_w, frame.frame_h
        hand_by_id = {hand.hand_id: hand for hand in frame.hands}

        events: list[HussEvent] = []
        sw = max(pose.shoulder_width, 0.12)

        for arm_id in ("real_right", "real_left"):
            hist = self._history[arm_id]
            sample_xy = None

            if arm_id in hand_by_id:
                p = hand_by_id[arm_id].raw_palm_norm
                sample_xy = (float(p[0]), float(p[1]))
            elif arm_id == "real_right" and pose.real_right_wrist_norm is not None:
                sample_xy = (
                    float(pose.real_right_wrist_norm[0]),
                    float(pose.real_right_wrist_norm[1]),
                )
            elif arm_id == "real_left" and pose.real_left_wrist_norm is not None:
                sample_xy = (
                    float(pose.real_left_wrist_norm[0]),
                    float(pose.real_left_wrist_norm[1]),
                )

            while hist and (now - hist[0][0]) > config.HUSS_HISTORY_SEC:
                hist.popleft()

            if sample_xy is None:
                if hist and (now - hist[-1][0]) > 0.20:
                    hist.clear()
                self.debug_info[arm_id]["vel_x"] = 0.0
                continue

            x_norm, y_norm = sample_xy
            rel_x = (x_norm - pose.torso_mid_x) / sw
            hist.append((now, x_norm, y_norm, rel_x))

            in_vertical_zone = config.HUSS_Y_MIN_NORM <= y_norm <= config.HUSS_Y_MAX_NORM

            vel_short = 0.0
            if len(hist) >= 2:
                ref_sample = hist[-2]
                for item in reversed(hist):
                    if (now - item[0]) >= 0.03:
                        ref_sample = item
                        break
                dt_short = max(now - ref_sample[0], 1e-3)
                vel_short = (rel_x - ref_sample[3]) / dt_short

            if arm_id == "real_right":
                if not self._armed[arm_id]:
                    self._peak_crossed_rel[arm_id] = min(self._peak_crossed_rel[arm_id], rel_x)
                    if (
                        rel_x > -config.HUSS_REARM_MARGIN
                        or (rel_x - self._peak_crossed_rel[arm_id]) >= config.HUSS_REARM_REBOUND
                    ):
                        self._armed[arm_id] = True

                peak_item = max(hist, key=lambda item: item[3])
                max_hist_rel = peak_item[3]
                disp_from_peak = rel_x - max_hist_rel
                vel_from_peak = disp_from_peak / max(now - peak_item[0], 0.03)
                vel_eff = min(vel_short, vel_from_peak)

                if (
                    self._armed[arm_id]
                    and now >= self._cooldown_until[arm_id]
                    and in_vertical_zone
                    and rel_x < -config.HUSS_CROSS_MARGIN
                    and max_hist_rel > -config.HUSS_HOME_MARGIN
                    and disp_from_peak < -config.HUSS_MIN_DISP_X
                    and vel_eff < -config.HUSS_MIN_VEL_X
                ):
                    self._armed[arm_id] = False
                    self._peak_crossed_rel[arm_id] = rel_x
                    self._cooldown_until[arm_id] = now + config.HUSS_COOLDOWN_SEC
                    self.last_trigger_time = now
                    events.append(
                        HussEvent(
                            hand_id=arm_id,
                            direction="right_to_left",
                            start_px=(peak_item[1] * w, peak_item[2] * h),
                            end_px=(x_norm * w, y_norm * h),
                            timestamp=now,
                        )
                    )
            else:
                if not self._armed[arm_id]:
                    self._peak_crossed_rel[arm_id] = max(self._peak_crossed_rel[arm_id], rel_x)
                    if (
                        rel_x < config.HUSS_REARM_MARGIN
                        or (self._peak_crossed_rel[arm_id] - rel_x) >= config.HUSS_REARM_REBOUND
                    ):
                        self._armed[arm_id] = True

                peak_item = min(hist, key=lambda item: item[3])
                min_hist_rel = peak_item[3]
                disp_from_peak = rel_x - min_hist_rel
                vel_from_peak = disp_from_peak / max(now - peak_item[0], 0.03)
                vel_eff = max(vel_short, vel_from_peak)

                if (
                    self._armed[arm_id]
                    and now >= self._cooldown_until[arm_id]
                    and in_vertical_zone
                    and rel_x > config.HUSS_CROSS_MARGIN
                    and min_hist_rel < config.HUSS_HOME_MARGIN
                    and disp_from_peak > config.HUSS_MIN_DISP_X
                    and vel_eff > config.HUSS_MIN_VEL_X
                ):
                    self._armed[arm_id] = False
                    self._peak_crossed_rel[arm_id] = rel_x
                    self._cooldown_until[arm_id] = now + config.HUSS_COOLDOWN_SEC
                    self.last_trigger_time = now
                    events.append(
                        HussEvent(
                            hand_id=arm_id,
                            direction="left_to_right",
                            start_px=(peak_item[1] * w, peak_item[2] * h),
                            end_px=(x_norm * w, y_norm * h),
                            timestamp=now,
                        )
                    )

            self.debug_info[arm_id] = {
                "rel_x": float(rel_x),
                "vel_x": float(vel_eff),
                "armed": bool(self._armed[arm_id]),
            }

        return events
