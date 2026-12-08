"""Low-latency polyphonic audio mixer with pitch shift, sustained Domain/Chidori channels & WAV tap."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

import config


class PolyphonicAudioEngine:
    """Mixes pitched SFX voices, sustained Domain/Chidori audio, ambient energy hum & procedural SFX."""

    def __init__(self, wav_path: Path = config.SFX_WAV_PATH) -> None:
        self.muted = False
        self._lock = threading.Lock()
        self._voices: list[list[object]] = []
        self._stream: sd.OutputStream | None = None
        self._sample_rate = config.SFX_SAMPLE_RATE

        self._huss_clip = self._load_wav_stereo(wav_path)
        if self._huss_clip is None:
            print(f"[audio] Warning: SFX clip missing at {wav_path}")
            self._huss_clip = np.zeros((1, 2), dtype=np.float32)

        self._build_procedural_sfx()

        domain_loaded = self._load_wav_stereo(config.DOMAIN_WAV_PATH)
        self._domain_clip = domain_loaded if domain_loaded is not None else self._sfx_domain
        self._chidori_clip = self._load_wav_stereo(config.CHIDORI_WAV_PATH)

        # Dedicated sustained channels: [active, pos, gain, fading_out]
        self._domain_state: list[object] = [False, 0, 1.0, False]
        self._chidori_state: list[object] = [False, 0, 0.88, False]

        self._hum_target_vol = 0.0
        self._hum_target_freq = 110.0
        self._hum_curr_vol = 0.0
        self._hum_curr_freq = 110.0
        self._crackle_target_vol = 0.0
        self._crackle_curr_vol = 0.0
        self._phase_a = 0.0
        self._phase_b = 0.0
        self._rng = np.random.default_rng(42)

        self._capturing_audio = False
        self._captured_blocks: list[np.ndarray] = []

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

    def _load_wav_stereo(self, path: Path) -> Optional[np.ndarray]:
        if not path.exists():
            return None
        sr, data = wavfile.read(str(path))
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
        return np.ascontiguousarray(audio, dtype=np.float32)

    @staticmethod
    def _to_stereo(mono: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.stack([mono, mono], axis=1), dtype=np.float32)

    def _build_procedural_sfx(self) -> None:
        sr = self._sample_rate
        rng = np.random.default_rng(7)

        t_bang = np.linspace(0.0, 0.19, int(sr * 0.19), endpoint=False, dtype=np.float32)
        f_bang = 165.0 * np.exp(-14.0 * t_bang) + 38.0
        ph_bang = 2.0 * math.pi * np.cumsum(f_bang) / sr
        sub_bang = np.sin(ph_bang) * np.exp(-15.0 * t_bang)
        snap = rng.standard_normal(len(t_bang)).astype(np.float32) * np.exp(-38.0 * t_bang)
        bang = np.tanh((0.85 * sub_bang + 0.55 * snap) * 1.6) * 0.72
        self._sfx_bang = self._to_stereo(bang)

        t_hp = np.linspace(0.0, 0.68, int(sr * 0.68), endpoint=False, dtype=np.float32)
        f_hp = 125.0 * np.exp(-6.5 * t_hp) + 34.0
        ph_hp = 2.0 * math.pi * np.cumsum(f_hp) / sr
        impact = np.sin(ph_hp) * np.exp(-4.8 * t_hp)
        swell = (
            np.sin(2.0 * math.pi * 220.0 * t_hp)
            + 0.7 * np.sin(2.0 * math.pi * 330.0 * t_hp)
            + 0.5 * np.sin(2.0 * math.pi * 440.0 * t_hp)
        ) * (1.0 - np.exp(-18.0 * t_hp)) * np.exp(-3.5 * t_hp)
        hp = np.tanh((0.75 * impact + 0.30 * swell) * 1.3) * 0.65
        self._sfx_hollow_purple = self._to_stereo(hp)

        t_dom = np.linspace(0.0, 0.90, int(sr * 0.90), endpoint=False, dtype=np.float32)
        env_dom = (1.0 - np.exp(-12.0 * t_dom)) * np.exp(-2.1 * t_dom)
        drone = 0.65 * np.sin(2.0 * math.pi * 65.0 * t_dom) + 0.45 * np.sin(
            2.0 * math.pi * 97.5 * t_dom
        )
        chime = 0.32 * np.sin(2.0 * math.pi * 880.0 * t_dom) * np.exp(-5.5 * t_dom)
        self._sfx_domain = self._to_stereo((drone * env_dom + chime) * 0.52)

        t_sh = np.linspace(0.0, 0.34, int(sr * 0.34), endpoint=False, dtype=np.float32)
        air = rng.standard_normal(len(t_sh)).astype(np.float32) * np.exp(-18.0 * t_sh) * 0.32
        spark = (
            np.sin(2.0 * math.pi * 1180.0 * t_sh) * np.exp(-14.0 * t_sh)
            + 0.8 * np.sin(2.0 * math.pi * 1640.0 * t_sh) * np.exp(-12.0 * t_sh)
            + 0.6 * np.sin(2.0 * math.pi * 2260.0 * t_sh) * np.exp(-16.0 * t_sh)
        ) * 0.25
        self._sfx_shatter = self._to_stereo(np.clip(air + spark, -0.9, 0.9))

        t_ch = np.linspace(0.0, 0.12, int(sr * 0.12), endpoint=False, dtype=np.float32)
        chime_ui = (
            np.sin(2.0 * math.pi * 660.0 * t_ch) * np.exp(-24.0 * t_ch)
            + 0.7 * np.sin(2.0 * math.pi * 990.0 * t_ch) * np.exp(-20.0 * t_ch)
        ) * 0.30
        self._sfx_chime = self._to_stereo(chime_ui)

    def _enqueue_clip(self, clip: np.ndarray, pitch: float = 1.0, gain: float = 1.0) -> None:
        if self.muted or self._stream is None or len(clip) <= 1:
            return
        pitch = float(np.clip(pitch, 0.5, 2.0))
        with self._lock:
            if len(self._voices) >= config.SFX_MAX_VOICES:
                self._voices.pop(0)
            self._voices.append([clip, 0.0, pitch, float(gain)])

    @staticmethod
    def _mix_sustained(
        outdata: np.ndarray,
        frames: int,
        clip: Optional[np.ndarray],
        state: list[object],
        fade_sec: float,
        sr: float,
        loop_bounds: Optional[tuple[int, int]] = None,
    ) -> None:
        if clip is None or not bool(state[0]) or len(clip) == 0:
            return

        pos = int(state[1])
        gain = float(state[2])
        fading = bool(state[3])
        clip_len = len(clip)

        written = 0
        while written < frames and bool(state[0]):
            if loop_bounds is not None and (not fading):
                loop_start, loop_end = loop_bounds
                loop_end = min(loop_end, clip_len)
                if pos >= loop_end:
                    pos = loop_start
                avail = loop_end - pos
            else:
                if pos >= clip_len:
                    state[0] = False
                    break
                avail = clip_len - pos

            n = min(frames - written, avail)
            if n <= 0:
                state[0] = False
                break

            seg = clip[pos : pos + n]
            if fading:
                step = 1.0 / max(fade_sec * sr, 1.0)
                ramps = np.maximum(0.0, gain - np.arange(1, n + 1, dtype=np.float32) * step)
                outdata[written : written + n] += seg * ramps[:, None]
                gain = float(ramps[-1])
                if gain <= 1e-4:
                    gain = 0.0
                    state[0] = False
            else:
                outdata[written : written + n] += seg * gain

            pos += n
            written += n

        state[1] = pos
        state[2] = gain

    def _audio_callback(
        self, outdata: np.ndarray, frames: int, _time_info: object, _status: object
    ) -> None:
        outdata.fill(0.0)
        sr = float(self._sample_rate)

        with self._lock:
            hum_t_vol = self._hum_target_vol
            hum_t_freq = self._hum_target_freq
            crackle_t_vol = self._crackle_target_vol

            remaining: list[list[object]] = []
            for voice in self._voices:
                clip, pos, pitch, gain = voice
                clip_len = len(clip)
                if pos >= clip_len - 1:
                    continue

                if abs(pitch - 1.0) < 1e-3:
                    ipos = int(pos)
                    n = min(frames, clip_len - ipos)
                    if n > 0:
                        outdata[:n] += clip[ipos : ipos + n] * gain
                        pos += n
                else:
                    max_n = int((clip_len - 1.0 - pos) / pitch)
                    n = min(frames, max(0, max_n))
                    if n > 0:
                        idx = pos + np.arange(n, dtype=np.float32) * pitch
                        i0 = idx.astype(np.int32)
                        frac = (idx - i0)[:, None]
                        samples = (1.0 - frac) * clip[i0] + frac * clip[i0 + 1]
                        outdata[:n] += samples * gain
                        pos = float(idx[-1] + pitch)

                if pos < clip_len - 1:
                    voice[1] = pos
                    remaining.append(voice)

            self._voices = remaining

            if not self.muted:
                self._mix_sustained(
                    outdata, frames, self._domain_clip, self._domain_state, fade_sec=0.30, sr=sr
                )
                loop_b = (int(0.45 * sr), int(3.50 * sr)) if self._chidori_clip is not None else None
                self._mix_sustained(
                    outdata,
                    frames,
                    self._chidori_clip,
                    self._chidori_state,
                    fade_sec=0.18,
                    sr=sr,
                    loop_bounds=loop_b,
                )

        self._hum_curr_vol += (hum_t_vol - self._hum_curr_vol) * 0.18
        self._hum_curr_freq += (hum_t_freq - self._hum_curr_freq) * 0.18
        self._crackle_curr_vol += (crackle_t_vol - self._crackle_curr_vol) * 0.25

        if not self.muted and self._hum_curr_vol > 1e-4:
            inc_a = 2.0 * math.pi * self._hum_curr_freq / sr
            inc_b = 2.0 * math.pi * (self._hum_curr_freq * 1.007) / sr
            ks = np.arange(frames, dtype=np.float32)
            tone = 0.55 * np.sin(self._phase_a + ks * inc_a) + 0.45 * np.sin(
                self._phase_b + ks * inc_b
            )
            outdata += (tone * self._hum_curr_vol)[:, None]
            self._phase_a = (self._phase_a + frames * inc_a) % (2.0 * math.pi)
            self._phase_b = (self._phase_b + frames * inc_b) % (2.0 * math.pi)

        if not self.muted and self._crackle_curr_vol > 1e-4:
            noise = self._rng.standard_normal(frames).astype(np.float32)
            bursts = (np.abs(noise) > 1.75).astype(np.float32) * noise
            outdata += (bursts * self._crackle_curr_vol)[:, None]

        np.clip(outdata, -1.0, 1.0, out=outdata)

        if self._capturing_audio:
            with self._lock:
                if self._capturing_audio:
                    self._captured_blocks.append(outdata.copy())

    def play(self, pitch: float = 1.0, gain: float = 1.0) -> None:
        self._enqueue_clip(self._huss_clip, pitch=pitch, gain=gain)

    def play_bang(self) -> None:
        self._enqueue_clip(self._sfx_bang, pitch=1.0, gain=0.95)

    def play_hollow_purple(self) -> None:
        self._enqueue_clip(self._sfx_hollow_purple, pitch=1.0, gain=0.95)

    def play_domain(self) -> None:
        self.start_domain()

    def start_domain(self) -> None:
        if self.muted or self._stream is None:
            return
        with self._lock:
            self._domain_state[0] = True
            self._domain_state[1] = 0
            self._domain_state[2] = 1.0
            self._domain_state[3] = False

    def stop_domain(self) -> None:
        with self._lock:
            if bool(self._domain_state[0]):
                self._domain_state[3] = True

    def start_chidori(self) -> None:
        if self.muted or self._stream is None or self._chidori_clip is None:
            return
        with self._lock:
            if not bool(self._chidori_state[0]) or bool(self._chidori_state[3]):
                self._chidori_state[0] = True
                self._chidori_state[1] = 0
                self._chidori_state[2] = 0.88
                self._chidori_state[3] = False

    def stop_chidori(self) -> None:
        with self._lock:
            if bool(self._chidori_state[0]):
                self._chidori_state[3] = True

    def play_shatter(self) -> None:
        self._enqueue_clip(self._sfx_shatter, pitch=1.0, gain=0.85)

    def play_chime(self) -> None:
        self._enqueue_clip(self._sfx_chime, pitch=1.0, gain=0.75)

    def set_ambient(self, hum_vol: float, hum_freq: float, crackle_vol: float = 0.0) -> None:
        with self._lock:
            self._hum_target_vol = float(np.clip(hum_vol, 0.0, config.AMBIENT_HUM_MAX_VOL))
            self._hum_target_freq = float(np.clip(hum_freq, 55.0, 420.0))
            self._crackle_target_vol = float(np.clip(crackle_vol, 0.0, 0.14))

    def start_audio_capture(self) -> None:
        with self._lock:
            self._captured_blocks.clear()
            self._capturing_audio = True

    def stop_audio_capture(self, wav_out_path: Path) -> bool:
        with self._lock:
            self._capturing_audio = False
            blocks = list(self._captured_blocks)
            self._captured_blocks.clear()

        if not blocks:
            return False
        audio = np.concatenate(blocks, axis=0)
        pcm = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
        wavfile.write(str(wav_out_path), self._sample_rate, pcm)
        return True

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            with self._lock:
                self._voices.clear()
                self._domain_state[0] = False
                self._chidori_state[0] = False
                self._hum_target_vol = 0.0
                self._crackle_target_vol = 0.0
        return self.muted

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
