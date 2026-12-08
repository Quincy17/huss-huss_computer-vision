"""Low-latency non-blocking polyphonic sound effects engine via sounddevice."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

import config


class PolyphonicAudioEngine:
    """Mixes up to SFX_MAX_VOICES overlapping clips in a persistent OutputStream."""

    def __init__(self, wav_path: Path = config.SFX_WAV_PATH) -> None:
        self.muted = False
        self._lock = threading.Lock()
        self._voices: list[int] = []
        self._stream: sd.OutputStream | None = None
        self._clip = np.zeros((1, 2), dtype=np.float32)
        self._sample_rate = config.SFX_SAMPLE_RATE

        if not wav_path.exists():
            print(f"[audio] Warning: SFX clip missing at {wav_path}")
            return

        sr, data = wavfile.read(str(wav_path))
        self._sample_rate = int(sr)

        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        else:
            audio = data.astype(np.float32)

        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        elif audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        else:
            audio = audio[:, :2]

        self._clip = np.ascontiguousarray(audio, dtype=np.float32)

        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=2,
                dtype="float32",
                blocksize=512,
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception as exc:
            print(f"[audio] Warning: could not start audio output stream ({exc})")
            self._stream = None

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time_info: object, _status: object) -> None:
        outdata.fill(0.0)
        clip_len = len(self._clip)
        if clip_len == 0:
            return

        with self._lock:
            if not self._voices:
                return
            remaining_voices: list[int] = []
            for pos in self._voices:
                avail = clip_len - pos
                if avail <= 0:
                    continue
                n = min(frames, avail)
                outdata[:n] += self._clip[pos : pos + n]
                if pos + n < clip_len:
                    remaining_voices.append(pos + n)
            self._voices = remaining_voices

        np.clip(outdata, -1.0, 1.0, out=outdata)

    def play(self) -> None:
        """Trigger one playback voice immediately without blocking."""
        if self.muted or self._stream is None:
            return
        with self._lock:
            if len(self._voices) >= config.SFX_MAX_VOICES:
                self._voices.pop(0)
            self._voices.append(0)

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            with self._lock:
                self._voices.clear()
        return self.muted

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
