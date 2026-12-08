"""Built-in clean MP4 + synced WAV recorder that excludes UI HUD overlays."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from src.audio_engine import PolyphonicAudioEngine


class CleanVideoRecorder:
    """Records clean composited frames to MP4 alongside synced mixed audio WAV."""

    def __init__(self) -> None:
        self._writer: Optional[cv2.VideoWriter] = None
        self._video_path: Optional[Path] = None
        self._audio_path: Optional[Path] = None
        self._start_t = 0.0
        self._size = (1280, 720)
        self._fps = float(config.RECORD_FPS)
        self._next_frame_t = 0.0
        self._last_frame: Optional[np.ndarray] = None

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def elapsed_sec(self) -> float:
        if not self.is_recording:
            return 0.0
        return max(0.0, time.perf_counter() - self._start_t)

    def start(self, width: int, height: int, audio_engine: PolyphonicAudioEngine) -> Path:
        config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._video_path = config.RECORDINGS_DIR / f"huss_cv_{stamp}.mp4"
        self._audio_path = config.RECORDINGS_DIR / f"huss_cv_{stamp}.wav"
        self._size = (int(width), int(height))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self._video_path), fourcc, self._fps, self._size)
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not open VideoWriter at {self._video_path}")

        self._writer = writer
        self._start_t = time.perf_counter()
        self._next_frame_t = self._start_t
        self._last_frame = None
        audio_engine.start_audio_capture()
        print(f"[rec] Recording started -> {self._video_path}")
        return self._video_path

    def write(self, clean_frame: np.ndarray) -> None:
        if self._writer is None:
            return
        fh, fw = clean_frame.shape[:2]
        if (fw, fh) != self._size:
            frame_out = cv2.resize(clean_frame, self._size, interpolation=cv2.INTER_LINEAR)
        else:
            frame_out = clean_frame

        now = time.perf_counter()
        frame_interval = 1.0 / self._fps
        if self._last_frame is None:
            self._writer.write(frame_out)
            self._next_frame_t = now + frame_interval
        else:
            # Keep constant-FPS video pacing synchronized with recorded WAV audio
            while self._next_frame_t <= now:
                self._writer.write(frame_out)
                self._next_frame_t += frame_interval
        self._last_frame = frame_out

    def stop(self, audio_engine: PolyphonicAudioEngine) -> Optional[Path]:
        if self._writer is None:
            return None
        self._writer.release()
        self._writer = None
        if self._audio_path is not None:
            saved_wav = audio_engine.stop_audio_capture(self._audio_path)
            if saved_wav:
                print(f"[rec] Saved clean video + audio -> {self._video_path} & {self._audio_path.name}")
            else:
                print(f"[rec] Saved clean video -> {self._video_path}")
        self._last_frame = None
        return self._video_path

    def toggle(self, width: int, height: int, audio_engine: PolyphonicAudioEngine) -> bool:
        if self.is_recording:
            self.stop(audio_engine)
            return False
        self.start(width, height, audio_engine)
        return True
