"""One-time setup script to download MediaPipe models and extract audio SFX clips."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import requests
from PySide6.QtCore import QCoreApplication, QTimer, QUrl
from PySide6.QtMultimedia import QAudioDecoder, QAudioFormat
from scipy.io import wavfile

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config


def download_file(url: str, dest: Path, min_bytes: int = 100_000) -> None:
    """Download a binary asset atomically unless a valid file already exists."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[setup] Model already exists: {dest.name} ({dest.stat().st_size:,} bytes)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[setup] Downloading {dest.name} from {url} ...")

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)

    if tmp_path.stat().st_size < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} is unexpectedly small.")

    tmp_path.replace(dest)
    print(f"[setup] Saved {dest} ({dest.stat().st_size:,} bytes)")


def extract_audio_clip(
    mp3_path: Path,
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 20.0,
    gain: float = 0.90,
    force: bool = False,
) -> None:
    """Decode an MP3 file with QtMultimedia and export a trimmed, normalized stereo WAV clip."""
    if wav_path.exists() and wav_path.stat().st_size > 1000 and not force:
        print(f"[setup] SFX already exists: {wav_path.name} ({wav_path.stat().st_size:,} bytes)")
        return

    if not mp3_path.exists():
        raise FileNotFoundError(f"Source audio not found: {mp3_path}")

    wav_path.parent.mkdir(parents=True, exist_ok=True)

    app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
    decoder = QAudioDecoder()
    fmt = QAudioFormat()
    fmt.setSampleRate(config.SFX_SAMPLE_RATE)
    fmt.setChannelCount(2)
    fmt.setSampleFormat(QAudioFormat.Int16)
    decoder.setAudioFormat(fmt)
    decoder.setSource(QUrl.fromLocalFile(str(mp3_path.resolve())))

    chunks: list[np.ndarray] = []
    decode_error: list[str] = []

    def on_ready() -> None:
        while decoder.bufferAvailable():
            buf = decoder.read()
            if buf.isValid():
                raw = bytes(buf.constData())
                if raw:
                    chunks.append(np.frombuffer(raw, dtype=np.int16))

    def on_finished() -> None:
        app.quit()

    def on_error(_err: object) -> None:
        decode_error.append(decoder.errorString())
        app.quit()

    decoder.bufferReady.connect(on_ready)
    decoder.finished.connect(on_finished)
    decoder.error.connect(on_error)

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(app.quit)
    timer.start(10_000)

    decoder.start()
    app.exec()

    if decode_error:
        raise RuntimeError(f"QAudioDecoder failed: {decode_error[0]}")
    if not chunks:
        raise RuntimeError(f"No audio samples decoded from {mp3_path}")

    pcm = np.concatenate(chunks)
    if pcm.size % 2 != 0:
        pcm = pcm[: pcm.size - 1]
    stereo = pcm.reshape(-1, 2).astype(np.float32) / 32768.0

    sr = config.SFX_SAMPLE_RATE
    start_idx = max(0, int(round(start_sec * sr)))
    end_idx = min(len(stereo), int(round(end_sec * sr)))
    if end_idx <= start_idx:
        raise ValueError(f"Invalid SFX slice range: {start_sec}s to {end_sec}s")

    clip = stereo[start_idx:end_idx].copy()

    fade_in_n = min(len(clip) // 4, int(round(fade_in_ms * sr / 1000.0)))
    fade_out_n = min(len(clip) // 3, int(round(fade_out_ms * sr / 1000.0)))
    if fade_in_n > 0:
        env_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)))
        clip[:fade_in_n] *= env_in[:, None]
    if fade_out_n > 0:
        env_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out_n, dtype=np.float32)))
        clip[-fade_out_n:] *= env_out[:, None]

    peak = float(np.max(np.abs(clip)))
    if peak > 1e-6:
        clip *= gain / peak

    out_int16 = np.clip(clip * 32767.0, -32768.0, 32767.0).astype(np.int16)
    tmp_wav = wav_path.with_suffix(".wav.tmp")
    wavfile.write(str(tmp_wav), sr, out_int16)
    tmp_wav.replace(wav_path)
    duration_ms = len(out_int16) / sr * 1000.0
    print(f"[setup] Extracted {wav_path.name}: {start_sec:.2f}s-{end_sec:.2f}s ({duration_ms:.0f} ms)")


def ensure_all_assets(force_sfx: bool = False) -> None:
    """Ensure MediaPipe task models and extracted SFX WAV clips exist."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    download_file(config.HAND_MODEL_URL, config.HAND_MODEL_PATH)
    download_file(config.POSE_MODEL_URL, config.POSE_MODEL_PATH)
    extract_audio_clip(
        config.SOURCE_MP3_PATH,
        config.SFX_WAV_PATH,
        config.SFX_START_SEC,
        config.SFX_END_SEC,
        fade_in_ms=config.SFX_FADE_IN_MS,
        fade_out_ms=config.SFX_FADE_OUT_MS,
        gain=config.SFX_GAIN,
        force=force_sfx,
    )
    if config.DOMAIN_MP3_PATH.exists():
        extract_audio_clip(
            config.DOMAIN_MP3_PATH,
            config.DOMAIN_WAV_PATH,
            config.DOMAIN_SFX_START_SEC,
            config.DOMAIN_SFX_END_SEC,
            fade_in_ms=10.0,
            fade_out_ms=40.0,
            gain=0.90,
            force=force_sfx,
        )
    if config.CHIDORI_MP3_PATH.exists():
        extract_audio_clip(
            config.CHIDORI_MP3_PATH,
            config.CHIDORI_WAV_PATH,
            config.CHIDORI_SFX_START_SEC,
            config.CHIDORI_SFX_END_SEC,
            fade_in_ms=5.0,
            fade_out_ms=40.0,
            gain=0.85,
            force=force_sfx,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup models and audio assets for Huss-Huss CV app.")
    parser.add_argument("--force-sfx", action="store_true", help="Re-extract WAV SFX clips from MP3 files")
    args = parser.parse_args()
    ensure_all_assets(force_sfx=args.force_sfx)


if __name__ == "__main__":
    main()
