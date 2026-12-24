import math
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy import signal

PC_TO_KEY = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
KEY_PREFER_FLAT = {
    "C": False, "Db": True, "D": False, "Eb": True, "E": False, "F": True,
    "Gb": True, "G": False, "Ab": True, "A": False, "Bb": True, "B": False,
}
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES  = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def load_audio_mono(path: Path, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        mono = data.mean(axis=1)
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        mono = arr.reshape(-1, nch).mean(axis=1)

    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        mono = signal.resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    return mono, sr


def midi_to_name(midi: int, prefer_flat: bool = True) -> str:
    names = FLAT_NAMES if prefer_flat else SHARP_NAMES
    pc = int(midi) % 12
    octv = int(midi) // 12 - 1
    return f"{names[pc]}{octv}"


def compute_stft_chroma(
    y: np.ndarray, sr: int, hop: int = 512, n_fft: int = 4096
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, Zxx = signal.stft(
        y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, padded=True
    )
    mag = np.abs(Zxx)
    rms = np.sqrt(np.mean(mag ** 2, axis=0) + 1e-12)

    valid = (freqs >= 65.0) & (freqs <= 2000.0)
    f_v = freqs[valid]
    m_v = mag[valid, :] ** 1.5

    midi_int = np.round(69.0 + 12.0 * np.log2(f_v / 440.0)).astype(np.int32)
    pc_v = midi_int % 12
    n_frames = mag.shape[1]

    chroma = np.zeros((12, n_frames), dtype=np.float64)
    bass_chroma = np.zeros((12, n_frames), dtype=np.float64)
    bass_mask = f_v <= 265.0
    for pc in range(12):
        idx = (pc_v == pc)
        if np.any(idx):
            chroma[pc] = m_v[idx].sum(axis=0)
        bidx = idx & bass_mask
        if np.any(bidx):
            bass_chroma[pc] = m_v[bidx].sum(axis=0)

    return times, chroma, bass_chroma, rms


def extract_melody_track(
    y_vocal: np.ndarray, sr: int, hop: int = 512, n_fft: int = 4096
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, Zxx = signal.stft(
        y_vocal, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, padded=True
    )
    mag = np.abs(Zxx)
    n_frames = mag.shape[1]

    cand_midis = np.arange(55, 82, dtype=np.int32)  # G3 .. A5
    cand_freqs = 440.0 * (2.0 ** ((cand_midis - 69.0) / 12.0))
    df = sr / float(n_fft)
    max_bin = mag.shape[0] - 1

    salience = np.zeros((len(cand_midis), n_frames), dtype=np.float32)
    harm_weights = [(1, 1.0), (2, 0.72), (3, 0.45), (4, 0.28)]

    for idx_m, f0 in enumerate(cand_freqs):
        acc = np.zeros(n_frames, dtype=np.float32)
        for h, w in harm_weights:
            b = int(round((f0 * h) / df))
            if 1 <= b < max_bin:
                acc += w * np.max(mag[b - 1:b + 2, :], axis=0)
        salience[idx_m] = acc

    best_idx = np.argmax(salience, axis=0)
    best_val = salience[best_idx, np.arange(n_frames)]
    med_val = np.median(salience, axis=0) + 1e-8
    snr = best_val / med_val

    peak_val = float(np.percentile(best_val, 95)) + 1e-8
    voiced = (best_val > peak_val * 0.14) & (snr > 2.15)

    midi_track = np.full(n_frames, np.nan, dtype=np.float64)
    midi_track[voiced] = cand_midis[best_idx[voiced]]
    return times, midi_track, best_val


def detect_key(chroma: np.ndarray) -> Tuple[str, int, bool]:
    avg = chroma.mean(axis=1)
    if avg.sum() < 1e-9:
        return "C", 0, False
    avg = avg / (np.linalg.norm(avg) + 1e-12)

    best_score = -1e9
    best_pc = 0
    best_minor = False
    for pc in range(12):
        pmaj = np.roll(KS_MAJOR, pc)
        pmaj = (pmaj - pmaj.mean()) / (np.linalg.norm(pmaj - pmaj.mean()) + 1e-12)
        sc_maj = float(np.dot(avg - avg.mean(), pmaj))
        if sc_maj > best_score:
            best_score, best_pc, best_minor = sc_maj, pc, False

        pmin = np.roll(KS_MINOR, pc)
        pmin = (pmin - pmin.mean()) / (np.linalg.norm(pmin - pmin.mean()) + 1e-12)
        sc_min = float(np.dot(avg - avg.mean(), pmin))
        if sc_min > best_score:
            best_score, best_pc, best_minor = sc_min, pc, True

    sig_pc = (best_pc + 3) % 12 if best_minor else best_pc
    return PC_TO_KEY[sig_pc], sig_pc, best_minor


def estimate_tempo_and_start(y: np.ndarray, sr: int, hop: int = 512) -> Tuple[int, float]:
    _, times, Zxx = signal.stft(y, fs=sr, window="hann", nperseg=2048, noverlap=2048 - hop)
    mag = np.abs(Zxx)
    diff = np.maximum(0.0, np.diff(np.log1p(10.0 * mag), axis=1))
    onset_env = diff.mean(axis=0)
    if len(onset_env) < 40:
        return 72, 0.0

    frame_rms = np.sqrt(np.mean(mag ** 2, axis=0))
    thresh = float(np.percentile(frame_rms, 90)) * 0.08
    active = np.where(frame_rms > thresh)[0]
    start_sec = float(times[active[0]]) if len(active) > 0 else 0.0

    env = onset_env - onset_env.mean()
    ac = signal.correlate(env, env, mode="full")[len(env) - 1:]
    fps = sr / float(hop)
    min_lag = max(1, int(round(fps * 60.0 / 138.0)))
    max_lag = min(len(ac) - 1, int(round(fps * 60.0 / 54.0)))
    if max_lag <= min_lag:
        return 72, start_sec

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * fps / lags
    prior = np.exp(-0.5 * ((np.log2(bpms / 78.0)) / 0.55) ** 2)
    scored = ac[min_lag:max_lag + 1] * prior
    best_lag = int(lags[int(np.argmax(scored))])
    bpm = int(round(60.0 * fps / best_lag))
    return max(56, min(132, bpm)), start_sec


def build_chord_templates(key_pc: int, prefer_flat: bool):
    names = FLAT_NAMES if prefer_flat else SHARP_NAMES
    specs = [
        (0, "",     [0, 4, 7], 1.12),
        (2, "m7",   [2, 5, 9, 0], 1.04),
        (4, "m7",   [4, 7, 11, 2], 1.02),
        (5, "",     [5, 9, 0], 1.10),
        (7, "",     [7, 11, 2], 1.10),
        (7, "7",    [7, 11, 2, 5], 1.06),
        (9, "m7",   [9, 0, 4, 7], 1.06),
        (11, "dim", [11, 2, 5], 0.90),
        (2, "",     [2, 6, 9], 0.96),
        (4, "",     [4, 8, 11], 0.96),
        (9, "",     [9, 1, 4], 0.96),
        (10, "",    [10, 2, 5], 0.94),
        (5, "m",    [5, 8, 0], 0.94),
    ]
    templates = []
    for deg, suf, rel_pcs, weight in specs:
        root_pc = (key_pc + deg) % 12
        abs_pcs = [(key_pc + p) % 12 for p in rel_pcs]
        vec = np.zeros(12, dtype=np.float64)
        for i, p in enumerate(abs_pcs):
            vec[p] = 1.25 if i == 0 else (1.0 if i < 3 else 0.72)
        vec = (vec / (np.linalg.norm(vec) + 1e-12)) * weight
        templates.append((f"{names[root_pc]}{suf}", root_pc, abs_pcs, vec))
    return templates


def match_chord(ch_vec, bass_vec, templates, prefer_flat: bool):
    norm = np.linalg.norm(ch_vec)
    if norm < 1e-9:
        t0 = templates[0]
        return t0[0], t0[1], t0[2]
    cv = ch_vec / norm
    bnorm = np.linalg.norm(bass_vec)
    bv = (bass_vec / bnorm) if bnorm > 1e-9 else np.zeros(12)

    best_score = -1e9
    best_tpl = templates[0]
    for tpl in templates:
        name, root_pc, abs_pcs, tvec = tpl
        sc = float(np.dot(cv, tvec)) + 0.18 * float(bv[root_pc])
        if sc > best_score:
            best_score = sc
            best_tpl = tpl

    name, root_pc, abs_pcs, _ = best_tpl
    bass_pc = root_pc
    if bnorm > 1e-9 and len(abs_pcs) >= 3:
        third_pc = abs_pcs[1]
        if bv[third_pc] > bv[root_pc] * 1.45 and bv[third_pc] > 0.45:
            names = FLAT_NAMES if prefer_flat else SHARP_NAMES
            bass_pc = third_pc
            name = f"{name}/{names[third_pc]}"
    return name, bass_pc, abs_pcs


def voice_satb_block(
    sop_midi: Optional[int],
    bass_pc: int,
    chord_pcs: List[int],
    prev_voices: Optional[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    """
    Generate smooth, non-crossing, piano-playable (Alto, Tenor, Bass) MIDI pitches:
      Bass (40..51, E2..Eb3) < Tenor (48..57, C3..A3) <= Alto (55..70, G3..Bb4) < Soprano
    """
    prev_a, prev_t, prev_b = prev_voices if prev_voices else (62, 53, 43)

    # 1. Bass in [40..51] (E2..Eb3) so Bass never crowds Tenor/Alto
    b_cands = [m for m in range(40, 52) if m % 12 == bass_pc]
    if not b_cands:
        b_cands = [40 + ((bass_pc - 40) % 12)]
    bass = min(b_cands, key=lambda m: abs(m - prev_b))

    # 2. Alto first (right hand below Soprano)
    if sop_midi is not None:
        a_hi = min(sop_midi - 2, 71)
        a_lo = max(sop_midi - 11, 55)
    else:
        a_hi, a_lo = 67, 57

    a_cands = [m for m in range(a_lo, a_hi + 1) if m % 12 in chord_pcs]
    if not a_cands and sop_midi is not None:
        a_cands = [m for m in range(max(53, sop_midi - 12), max(54, sop_midi - 1)) if m % 12 in chord_pcs]
    if not a_cands:
        a_cands = [m for m in range(55, 68) if m % 12 in chord_pcs] or [57]
    if sop_midi is not None:
        diff_a = [m for m in a_cands if m % 12 != (sop_midi % 12)]
        if diff_a:
            a_cands = diff_a
    alto = min(a_cands, key=lambda m: abs(m - prev_a))

    # 3. Tenor strictly between Bass and Alto (within 1 octave of Bass)
    t_lo = max(bass + 3, 47)
    t_hi = min(bass + 12, alto - 1, 59)
    t_cands = [m for m in range(t_lo, t_hi + 1) if m % 12 in chord_pcs]
    if not t_cands:
        t_cands = [m for m in range(bass + 3, min(bass + 12, alto) + 1) if m % 12 in chord_pcs]
    if not t_cands:
        t_cands = [min(alto - 1, bass + 7)]
    tenor = min(t_cands, key=lambda m: abs(m - prev_t))

    return alto, tenor, bass


def transcribe_audio_to_satb(
    vocals_wav: Optional[Path],
    no_vocals_wav: Path,
    title: str = "자동 악보",
    max_bars: int = 48,
) -> dict:
    y_acc, sr = load_audio_mono(no_vocals_wav, target_sr=22050)
    if vocals_wav is not None and vocals_wav.exists():
        y_vox, _ = load_audio_mono(vocals_wav, target_sr=22050)
    else:
        y_vox = y_acc

    vox_rms = float(np.sqrt(np.mean(y_vox ** 2) + 1e-12))
    acc_rms = float(np.sqrt(np.mean(y_acc ** 2) + 1e-12))
    use_melody_src = y_vox if vox_rms > acc_rms * 0.08 else y_acc

    hop = 512
    times, chroma, bass_chroma, _ = compute_stft_chroma(y_acc, sr, hop=hop)
    key_name, key_pc, _ = detect_key(chroma)
    prefer_flat = KEY_PREFER_FLAT[key_name]
    bpm, start_sec = estimate_tempo_and_start(y_acc, sr, hop=hop)

    mel_times, mel_midis, _ = extract_melody_track(use_melody_src, sr, hop=hop)
    diatonic_pcs = {(key_pc + s) % 12 for s in (0, 2, 4, 5, 7, 9, 11)}
    templates = build_chord_templates(key_pc, prefer_flat)

    spb = 60.0 / float(bpm)
    bar_sec = 4.0 * spb
    total_sec = len(y_acc) / float(sr)
    n_bars = int(math.floor((total_sec - start_sec) / bar_sec))
    n_bars = max(4, min(max_bars, n_bars))
    if n_bars > 4 and n_bars % 4 != 0:
        n_bars = min(max_bars, ((n_bars + 3) // 4) * 4)

    systems: List[List[list]] = []
    satb_bars: List[list] = []
    prev_voices: Optional[Tuple[int, int, int]] = None

    for bar_idx in range(n_bars):
        t0 = start_sec + bar_idx * bar_sec

        half_chords = []
        for h in range(2):
            hs = t0 + h * 2.0 * spb
            he = hs + 2.0 * spb
            fmask = (times >= hs) & (times < he)
            if np.any(fmask):
                cvec = chroma[:, fmask].mean(axis=1)
                bvec = bass_chroma[:, fmask].mean(axis=1)
            else:
                cvec = np.zeros(12)
                bvec = np.zeros(12)
            half_chords.append(match_chord(cvec, bvec, templates, prefer_flat))

        slot_pitches: List[Optional[int]] = []
        for s in range(8):
            ss = t0 + s * 0.5 * spb
            se = ss + 0.5 * spb
            mmask = (mel_times >= ss) & (mel_times < se)
            vals = mel_midis[mmask]
            vals = vals[~np.isnan(vals)]
            if len(vals) >= max(2, int(mmask.sum() * 0.32)):
                m_med = int(round(float(np.median(vals))))
                while m_med < 60:
                    m_med += 12
                while m_med > 79:
                    m_med -= 12
                chord_pcs = half_chords[0 if s < 4 else 1][2]
                if (m_med % 12) not in diatonic_pcs and (m_med % 12) not in chord_pcs:
                    for delta in (-1, 1):
                        if ((m_med + delta) % 12) in chord_pcs:
                            m_med += delta
                            break
                slot_pitches.append(m_med)
            else:
                slot_pitches.append(None)

        mel_events = []
        for half_idx in (0, 1):
            start_slot = half_idx * 4
            chord_name = half_chords[half_idx][0]
            if half_idx == 1 and chord_name == half_chords[0][0]:
                chord_name = None

            i = start_slot
            end_slot = start_slot + 4
            first_in_half = True
            while i < end_slot:
                p = slot_pitches[i]
                j = i + 1
                while j < end_slot and slot_pitches[j] == p:
                    j += 1
                dur = (j - i) * 0.5
                p_str = "R" if p is None else midi_to_name(p, prefer_flat)
                ch_sym = chord_name if first_in_half else None
                first_in_half = False
                mel_events.append([p_str, dur, "", ch_sym, False])
                i = j

        if len(mel_events) == 2 and mel_events[0][0] == mel_events[1][0] and mel_events[1][3] is None:
            mel_events = [[mel_events[0][0], 4.0, "", mel_events[0][3], False]]

        bar_satb = []
        for beat in range(4):
            h_idx = 0 if beat < 2 else 1
            ch_name, bass_pc, ch_pcs = half_chords[h_idx]
            sop_p = slot_pitches[beat * 2] or slot_pitches[beat * 2 + 1]
            a_m, t_m, b_m = voice_satb_block(sop_p, bass_pc, ch_pcs, prev_voices)
            prev_voices = (a_m, t_m, b_m)
            bar_satb.append([
                float(beat),
                1.0,
                ch_name if (beat == 0 or (beat == 2 and ch_name != half_chords[0][0])) else None,
                midi_to_name(a_m, prefer_flat),
                midi_to_name(t_m, prefer_flat),
                midi_to_name(b_m, prefer_flat),
            ])

        satb_bars.append(bar_satb)
        if bar_idx % 4 == 0:
            systems.append([])
        systems[-1].append(mel_events)

    sec_labels = {"0": f"1마디 · 자동 4성부 ({bpm} BPM)"}
    for s_idx in range(2, len(systems), 2):
        sec_labels[str(s_idx)] = f"{s_idx * 4 + 1}마디"

    return {
        "title": title,
        "composer": f"AI 음원 분석 4성부 악보 · 원곡 {key_name}키 ({bpm} BPM)",
        "originalKey": key_name,
        "defaultKey": key_name,
        "timeSig": "4/4",
        "defaultBpm": bpm,
        "isAutoTranscribed": True,
        "sectionLabels": sec_labels,
        "systems": systems,
        "satb": satb_bars,
    }
