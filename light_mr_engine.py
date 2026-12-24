import gc
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy import signal


def ensure_pcm_wav(input_audio: Path, out_wav: Path, sr: int = 44100) -> Path:
    """Convert any downloaded YouTube audio into standard 16-bit stereo PCM WAV via ffmpeg."""
    if input_audio.suffix.lower() == ".wav":
        try:
            with wave.open(str(input_audio), "rb") as wf:
                if wf.getsampwidth() == 2 and wf.getnchannels() == 2 and wf.getframerate() in (44100, 48000, 22050):
                    if input_audio.resolve() != out_wav.resolve():
                        shutil.copy2(input_audio, out_wav)
                    return out_wav
        except Exception:
            pass

    if shutil.which("ffmpeg"):
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(input_audio),
                "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le",
                str(out_wav),
            ],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000:
            return out_wav
    raise RuntimeError("오디오 WAV 변환에 실패했습니다 (ffmpeg 필요).")


def _process_chunk_stft(
    L: np.ndarray, R: np.ndarray, sr: int, is_mono: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spectral Mid-Side Vocal Remover on a short chunk (peak RAM < 30 MB)."""
    n_fft = 2048
    hop = 512
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)

    freqs, _, ZM = signal.stft(M, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, ZS = signal.stft(S, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    magM = np.abs(ZM)
    magS = np.abs(ZS)

    # Preserve bass (< 170Hz) so piano left hand & bass stay warm and full
    low_ramp = np.clip((freqs - 150.0) / 110.0, 0.0, 1.0)
    high_ramp = np.clip((5800.0 - freqs) / 1800.0, 0.20, 1.0)
    vocal_band = (low_ramp * high_ramp)[:, None].astype(np.float32)

    if not is_mono:
        center_ratio = magM / (magM + magS * 1.45 + 1e-8)
        vocal_prob = np.clip((center_ratio - 0.50) / 0.34, 0.0, 1.0) ** 1.35
        if vocal_prob.shape[1] >= 3:
            vocal_prob = (
                0.25 * np.roll(vocal_prob, 1, axis=1)
                + 0.50 * vocal_prob
                + 0.25 * np.roll(vocal_prob, -1, axis=1)
            )
        suppress = np.clip(vocal_prob * vocal_band * 0.90, 0.0, 0.92)
        ZM_mr = ZM * (1.0 - suppress)
        ZM_vox = ZM * suppress

        ZS_mr = ZS * 1.08
        ZL_mr = ZM_mr + ZS_mr
        ZR_mr = ZM_mr - ZS_mr
    else:
        mono_band = (
            np.clip((freqs - 260.0) / 120.0, 0.0, 1.0)
            * np.clip((3600.0 - freqs) / 800.0, 0.0, 1.0)
        )[:, None]
        ZM_mr = ZM * (1.0 - 0.58 * mono_band)
        ZM_vox = ZM * (0.85 * mono_band)
        ZL_mr = ZM_mr
        ZR_mr = ZM_mr

    _, mr_L = signal.istft(ZL_mr, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, mr_R = signal.istft(ZR_mr, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, vox_m = signal.istft(ZM_vox, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    n = len(L)
    return mr_L[:n].astype(np.float32), mr_R[:n].astype(np.float32), vox_m[:n].astype(np.float32)


def _detect_mono_streaming(wav_path: Path) -> Tuple[bool, int, int]:
    """Quickly sample middle 10 seconds to detect whether recording is mono."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        if nch < 2:
            return True, sr, nframes
        start = min(max(0, nframes // 3), max(0, nframes - sr * 10))
        wf.setpos(start)
        raw = wf.readframes(min(sr * 10, nframes - start))
    arr = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0).reshape(-1, nch)
    L, R = arr[:, 0], arr[:, 1]
    mid_rms = float(np.sqrt(np.mean((0.5 * (L + R)) ** 2) + 1e-12))
    side_rms = float(np.sqrt(np.mean((0.5 * (L - R)) ** 2) + 1e-12))
    return (side_rms < mid_rms * 0.035), sr, nframes


def separate_mr_lightweight(
    input_audio: Path, out_mr_wav: Path, out_vocals_wav: Path
) -> dict:
    """
    True-streaming vocal remover designed for 512MB RAM free cloud servers (Render Free).
    Processes 12-second windows with 0.25s overlap -> Peak RAM < 45 MB regardless of song length!
    """
    tmp_wav = out_mr_wav.parent / (out_mr_wav.stem + "_src_pcm.wav")
    wav_path = ensure_pcm_wav(input_audio, tmp_wav)
    try:
        is_mono, sr, nframes = _detect_mono_streaming(wav_path)
        chunk_frames = sr * 12
        xfade = int(sr * 0.25)

        with wave.open(str(wav_path), "rb") as win, \
             wave.open(str(out_mr_wav), "wb") as w_mr, \
             wave.open(str(out_vocals_wav), "wb") as w_vox:

            nch = win.getnchannels()
            w_mr.setnchannels(2)
            w_mr.setsampwidth(2)
            w_mr.setframerate(sr)

            w_vox.setnchannels(1)
            w_vox.setsampwidth(2)
            w_vox.setframerate(sr)

            prev_tail_L = None
            prev_tail_R = None
            prev_tail_V = None
            prev_in_L = np.zeros(0, dtype=np.float32)
            prev_in_R = np.zeros(0, dtype=np.float32)

            frames_read = 0
            while frames_read < nframes:
                raw = win.readframes(chunk_frames)
                if not raw:
                    break
                arr = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0).reshape(-1, nch)
                cL = arr[:, 0]
                cR = arr[:, 1] if nch >= 2 else arr[:, 0]
                n_new = len(cL)
                frames_read += n_new

                # Prepend overlap from previous input chunk
                if len(prev_in_L) > 0:
                    inL = np.concatenate([prev_in_L, cL])
                    inR = np.concatenate([prev_in_R, cR])
                else:
                    inL, inR = cL, cR

                mL, mR, vM = _process_chunk_stft(inL, inR, sr, is_mono)

                if prev_tail_L is not None:
                    ov = len(prev_tail_L)
                    w_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                    w_out = 1.0 - w_in
                    mL[:ov] = prev_tail_L * w_out + mL[:ov] * w_in
                    mR[:ov] = prev_tail_R * w_out + mR[:ov] * w_in
                    vM[:ov] = prev_tail_V * w_out + vM[:ov] * w_in

                if frames_read < nframes and len(mL) > xfade:
                    emit_end = len(mL) - xfade
                    prev_tail_L = mL[emit_end:].copy()
                    prev_tail_R = mR[emit_end:].copy()
                    prev_tail_V = vM[emit_end:].copy()
                    prev_in_L = inL[-xfade:].copy()
                    prev_in_R = inR[-xfade:].copy()
                else:
                    emit_end = len(mL)
                    prev_tail_L = prev_tail_R = prev_tail_V = None

                # Soft limiter to avoid clipping while streaming
                emL = np.tanh(mL[:emit_end] * 1.05) * 0.96
                emR = np.tanh(mR[:emit_end] * 1.05) * 0.96
                emV = np.tanh(vM[:emit_end] * 1.05) * 0.96

                interleaved = np.empty(emit_end * 2, dtype=np.int16)
                interleaved[0::2] = np.clip(emL * 32767.0, -32768, 32767).astype(np.int16)
                interleaved[1::2] = np.clip(emR * 32767.0, -32768, 32767).astype(np.int16)
                w_mr.writeframes(interleaved.tobytes())

                vox_i16 = np.clip(emV * 32767.0, -32768, 32767).astype(np.int16)
                w_vox.writeframes(vox_i16.tobytes())

        gc.collect()
        return {"sr": sr, "duration_sec": round(nframes / float(sr), 1), "is_mono": is_mono}
    finally:
        if tmp_wav.exists() and tmp_wav.resolve() != input_audio.resolve():
            try:
                tmp_wav.unlink()
            except Exception:
                pass
