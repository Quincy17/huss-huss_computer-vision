"""Cached bold subtitle renderer with neon highlight pill, anime callouts, and half-res slash FX."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config


@dataclass
class _SlashTrail:
    start_px: tuple[float, float]
    end_px: tuple[float, float]
    trigger_t: float
    direction: str


class SubtitleFXRenderer:
    """Renders kinetic combo 'HUSS!' subtitles & anime callouts with cached RGBA patches."""

    def __init__(self) -> None:
        self._combo_count = 0
        self._streak_total = 0
        self._last_trigger_t = -10.0
        self._mode = "HUSS"  # "HUSS" or "CALLOUT"
        self._callout_text = ""
        self._callout_accent_rgb = (195, 80, 255)
        self._slashes: list[_SlashTrail] = []
        self._base_font_size = 58
        self._font_path = self._find_bold_font()
        self._font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

        self._patch_cache_key: Optional[tuple] = None
        self._patch_cache_rgba: Optional[np.ndarray] = None

    @staticmethod
    def _find_bold_font() -> Optional[str]:
        candidates = [
            r"C:\Windows\Fonts\impact.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
        ]
        for path in candidates:
            try:
                ImageFont.truetype(path, 48)
                return path
            except Exception:
                continue
        return None

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        size = max(14, int(size))
        if size not in self._font_cache:
            if self._font_path is not None:
                self._font_cache[size] = ImageFont.truetype(self._font_path, size)
            else:
                self._font_cache[size] = ImageFont.load_default()
        return self._font_cache[size]

    @property
    def current_streak(self) -> int:
        return self._streak_total

    def trigger(
        self,
        now: float,
        direction: str = "right_to_left",
        start_px: Optional[tuple[float, float]] = None,
        end_px: Optional[tuple[float, float]] = None,
        frame_shape: tuple[int, int] = (720, 1280),
    ) -> int:
        if self._mode == "HUSS" and (now - self._last_trigger_t) <= config.SUBTITLE_COMBO_WINDOW_SEC:
            self._streak_total += 1
            self._combo_count = min(self._combo_count + 1, config.SUBTITLE_MAX_WORDS)
        else:
            self._streak_total = 1
            self._combo_count = 1
        self._mode = "HUSS"
        self._last_trigger_t = now

        if start_px is None or end_px is None:
            fh, fw = frame_shape
            cy = fh * 0.48
            if direction == "right_to_left":
                start_px = (fw * 0.66, cy - 30.0)
                end_px = (fw * 0.34, cy + 25.0)
            else:
                start_px = (fw * 0.34, cy - 30.0)
                end_px = (fw * 0.66, cy + 25.0)

        self._slashes.append(
            _SlashTrail(start_px=start_px, end_px=end_px, trigger_t=now, direction=direction)
        )
        return self._streak_total

    def trigger_callout(
        self,
        now: float,
        text: str,
        accent_rgb: tuple[int, int, int] = (195, 80, 255),
    ) -> None:
        """Show a bold highlighted anime jutsu title without overwriting combo timing poorly."""
        self._mode = "CALLOUT"
        self._callout_text = text
        self._callout_accent_rgb = accent_rgb
        self._last_trigger_t = now

    def _render_slashes(self, frame: np.ndarray, now: float) -> np.ndarray:
        active = [s for s in self._slashes if (now - s.trigger_t) < config.SLASH_DURATION_SEC]
        self._slashes = active
        if not active:
            return frame

        fh, fw = frame.shape[:2]
        overlay = np.zeros((max(1, fh // 2), max(1, fw // 2), 3), dtype=np.uint8)
        for slash in active:
            age = now - slash.trigger_t
            p = age / config.SLASH_DURATION_SEC
            fade = max(0.0, 1.0 - p * p)

            p0 = np.array(slash.start_px, dtype=np.float32) * 0.5
            p1 = np.array(slash.end_px, dtype=np.float32) * 0.5
            mid = 0.5 * (p0 + p1) + np.array([0.0, -14.0], dtype=np.float32)

            ts = np.linspace(0.0, 1.0, 14)[:, None]
            arc = ((1.0 - ts) ** 2) * p0 + 2.0 * (1.0 - ts) * ts * mid + (ts**2) * p1
            pts = np.round(arc).astype(np.int32)

            outer_col = (0, int(230 * fade), int(255 * fade))
            core_col = (int(255 * fade), int(255 * fade), int(255 * fade))
            for i in range(len(pts) - 1):
                taper = math.sin(math.pi * (i + 0.5) / (len(pts) - 1))
                thick = max(1, int(7 * taper * fade))
                cv2.line(overlay, tuple(pts[i]), tuple(pts[i + 1]), outer_col, thick, cv2.LINE_AA)
                cv2.line(
                    overlay,
                    tuple(pts[i]),
                    tuple(pts[i + 1]),
                    core_col,
                    max(1, thick // 3),
                    cv2.LINE_AA,
                )

            dir_vec = p1 - p0
            norm = float(np.linalg.norm(dir_vec))
            if norm > 1e-3:
                u = dir_vec / norm
                perp = np.array([-u[1], u[0]], dtype=np.float32)
                for sign in (-1.0, 1.0):
                    sp = p1 + u * (12.0 * p) + perp * (sign * 11.0 * p)
                    cv2.circle(
                        overlay,
                        (int(sp[0]), int(sp[1])),
                        max(1, int(3 * fade)),
                        (80, int(245 * fade), int(255 * fade)),
                        -1,
                        cv2.LINE_AA,
                    )

        blurred = cv2.GaussianBlur(overlay, (0, 0), sigmaX=3.5)
        full_slash = cv2.resize(cv2.add(overlay, blurred), (fw, fh), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(frame, 1.0, full_slash, 0.9, 0)

    def _compute_anim_state(self, age: float) -> tuple[float, float]:
        pop = config.SUBTITLE_POP_SEC
        hold = config.SUBTITLE_HOLD_SEC + (0.25 if self._mode == "CALLOUT" else 0.0)
        fade = config.SUBTITLE_FADE_SEC

        if age < pop:
            t = age / max(pop, 1e-4)
            scale = 0.65 + 0.59 * math.sin(t * math.pi * 0.72)
            if t > 0.75:
                scale = 1.24 - 0.24 * ((t - 0.75) / 0.25)
            alpha = min(1.0, t * 2.2)
            return scale, alpha
        if age < pop + hold:
            return 1.0, 1.0
        t_fade = (age - pop - hold) / max(fade, 1e-4)
        alpha = max(0.0, 1.0 - t_fade)
        scale = 1.0 + 0.06 * t_fade
        return scale, alpha

    def _build_subtitle_patch(self, font_px: int) -> np.ndarray:
        font = self._get_font(font_px)

        if self._mode == "CALLOUT":
            words = [self._callout_text]
            pill_rgb = self._callout_accent_rgb
            ink_rgb = (255, 255, 255)
            stroke_rgb = (16, 12, 28)
            streak_badge = 0
        else:
            words = ["HUSS" for _ in range(self._combo_count - 1)] + ["HUSS!"]
            pill_rgb = (255, 232, 18)
            ink_rgb = (18, 22, 34)
            stroke_rgb = (255, 255, 255)
            streak_badge = self._streak_total

        gap = max(12, int(font_px * 0.28))
        dummy = Image.new("RGBA", (8, 8))
        d_draw = ImageDraw.Draw(dummy)
        boxes = [d_draw.textbbox((0, 0), w_txt, font=font, stroke_width=4) for w_txt in words]
        widths = [b[2] - b[0] for b in boxes]
        heights = [b[3] - b[1] for b in boxes]

        pad_x = max(28, int(font_px * 0.55))
        pad_y = max(22, int(font_px * 0.45))
        pill_pad_x = max(14, int(font_px * 0.30))
        pill_pad_y = max(8, int(font_px * 0.16))

        total_w = sum(widths) + gap * (len(words) - 1) + pill_pad_x * 2 + pad_x * 2
        max_h = max(heights) + pill_pad_y * 2 + pad_y * 2

        patch = Image.new("RGBA", (total_w, max_h), (0, 0, 0, 0))
        glow_layer = Image.new("RGBA", (total_w, max_h), (0, 0, 0, 0))
        g_draw = ImageDraw.Draw(glow_layer)

        cursor_x = pad_x
        center_y = max_h // 2
        word_positions: list[tuple[int, int, int, int, str]] = []
        for idx, w_txt in enumerate(words):
            bw, bh = widths[idx], heights[idx]
            x0 = cursor_x
            y0 = center_y - bh // 2 - boxes[idx][1]
            word_positions.append((x0, y0, bw, bh, w_txt))
            cursor_x += bw + gap

        lx0, _ly0, lbw, lbh, _ = word_positions[-1]
        pill_rect = [
            lx0 - pill_pad_x,
            center_y - lbh // 2 - pill_pad_y,
            lx0 + lbw + pill_pad_x,
            center_y + lbh // 2 + pill_pad_y,
        ]
        radius = max(10, int(font_px * 0.24))

        g_draw.rounded_rectangle(
            [pill_rect[0] - 6, pill_rect[1] - 6, pill_rect[2] + 6, pill_rect[3] + 6],
            radius=radius + 6,
            fill=(pill_rgb[0], pill_rgb[1], pill_rgb[2], 225),
        )
        glow_rgba = np.array(glow_layer, dtype=np.uint8)
        sigma = max(4.0, float(font_px) * 0.16)
        glow_rgba = cv2.GaussianBlur(glow_rgba, (0, 0), sigmaX=sigma)
        patch = Image.alpha_composite(patch, Image.fromarray(glow_rgba, mode="RGBA"))
        p_draw = ImageDraw.Draw(patch)

        p_draw.rounded_rectangle(
            pill_rect,
            radius=radius,
            fill=(pill_rgb[0], pill_rgb[1], pill_rgb[2], 242),
            outline=(255, 255, 255, 255),
            width=3,
        )

        for idx, (x0, y0, _bw, _bh, w_txt) in enumerate(word_positions):
            is_active = idx == len(word_positions) - 1
            if is_active:
                p_draw.text((x0 + 2, y0 + 2), w_txt, font=font, fill=(0, 0, 0, 140))
                p_draw.text(
                    (x0, y0),
                    w_txt,
                    font=font,
                    fill=(ink_rgb[0], ink_rgb[1], ink_rgb[2], 255),
                    stroke_width=3 if self._mode == "CALLOUT" else 2,
                    stroke_fill=(stroke_rgb[0], stroke_rgb[1], stroke_rgb[2], 215),
                )
            else:
                p_draw.text(
                    (x0, y0),
                    w_txt,
                    font=font,
                    fill=(255, 255, 255, 245),
                    stroke_width=4,
                    stroke_fill=(12, 16, 26, 255),
                )

        if streak_badge >= 4:
            badge_font = self._get_font(max(16, int(font_px * 0.40)))
            badge_txt = f"x{streak_badge}"
            p_draw.text(
                (pill_rect[2] - 10, pill_rect[1] - 14),
                badge_txt,
                font=badge_font,
                fill=(0, 245, 255, 255),
                stroke_width=3,
                stroke_fill=(10, 15, 30, 255),
            )

        return np.array(patch, dtype=np.uint8)

    def render(self, frame: np.ndarray, now: float) -> np.ndarray:
        frame = self._render_slashes(frame, now)

        extra_hold = 0.25 if self._mode == "CALLOUT" else 0.0
        total_life = (
            config.SUBTITLE_POP_SEC + config.SUBTITLE_HOLD_SEC + extra_hold + config.SUBTITLE_FADE_SEC
        )
        age = now - self._last_trigger_t
        if age < 0.0 or age > total_life or (self._mode == "HUSS" and self._combo_count <= 0):
            return frame

        scale, alpha = self._compute_anim_state(age)
        if alpha <= 0.01:
            return frame

        fh, fw = frame.shape[:2]
        base_sz = self._base_font_size * (0.85 if self._mode == "CALLOUT" else 1.0)
        font_px = max(24, int(base_sz * (fh / 720.0) * scale))

        cache_key = (
            self._mode,
            self._combo_count,
            self._streak_total if self._streak_total >= 4 else 0,
            self._callout_text,
            self._callout_accent_rgb,
            font_px,
        )
        if self._patch_cache_key != cache_key or self._patch_cache_rgba is None:
            self._patch_cache_rgba = self._build_subtitle_patch(font_px)
            self._patch_cache_key = cache_key

        rgba = self._patch_cache_rgba
        max_h, total_w = rgba.shape[:2]

        fg_bgr = rgba[:, :, [2, 1, 0]].astype(np.float32)
        fg_a = (rgba[:, :, 3:4].astype(np.float32) / 255.0) * alpha

        cx = fw // 2
        cy = int(fh * (0.80 if self._mode == "CALLOUT" else 0.76))
        x1 = cx - total_w // 2
        y1 = cy - max_h // 2
        x2 = x1 + total_w
        y2 = y1 + max_h

        sx1 = max(0, -x1)
        sy1 = max(0, -y1)
        dx1 = max(0, x1)
        dy1 = max(0, y1)
        dx2 = min(fw, x2)
        dy2 = min(fh, y2)

        if dx2 <= dx1 or dy2 <= dy1:
            return frame

        roi_w = dx2 - dx1
        roi_h = dy2 - dy1
        roi = frame[dy1:dy2, dx1:dx2].astype(np.float32)
        fg_crop = fg_bgr[sy1 : sy1 + roi_h, sx1 : sx1 + roi_w]
        a_crop = fg_a[sy1 : sy1 + roi_h, sx1 : sx1 + roi_w]

        blended = roi * (1.0 - a_crop) + fg_crop * a_crop
        frame[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame
