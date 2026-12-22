#!/usr/bin/env python3
"""
piano_tuner.py - real-time High-Definition tuner for an 88-key acoustic piano (A0 27.50 Hz .. C8 4186.01 Hz)

Dependencies:  numpy, sounddevice   (sounddevice needs PortAudio)
  Windows:  pip install numpy sounddevice
  Linux:    pip install numpy sounddevice   (+ sudo apt install libportaudio2)
  macOS:    pip install numpy sounddevice   (+ brew install portaudio)

Usage:
  python piano_tuner.py                 # auto-detect, Railsback stretch, A4 = 440
  python piano_tuner.py --et            # equal temperament
  python piano_tuner.py --a4 442        # different reference pitch
  python piano_tuner.py --lock A4       # start locked to A4
  python piano_tuner.py --list-devices  # show audio input devices
  python piano_tuner.py --device 2      # pick an input device
  python piano_tuner.py --selftest      # test the pitch detector on synthetic tones (no mic)
  python piano_tuner.py --calibrate     # Calibrate My Piano: measure inharmonicity, build custom stretch
  python piano_tuner.py --custom        # tune with the Custom (My Piano) curve
  python piano_tuner.py --profile FILE  # use/save a profile JSON (default ~/.piano_tuner_profile.json)

Keys while running:
  Left / Right (or , / .)  step the locked key down / up one semitone
  [ / ]                    step one octave
  l                        toggle lock <-> auto-detect (locks onto the current note)
  s                        cycle Railsback stretch / equal temperament / Custom (My Piano)
  c                        Calibrate My Piano (interactive)
  m                        mark / unmark the current key as tuned
  t                        play / stop the reference tone for the target key
  + / -                    A4 reference +/- 0.5 Hz
  q                        quit

How the pitch is measured:
  1. YIN (cumulative-mean-normalised difference) with parabolic interpolation gives a
     coarse pitch from the latest 8192 samples (16384 when locked).
  2. Piano strings are stiff, so their upper partials are stretched sharp and pull a
     plain period estimate sharp. The partial nearest the coarse estimate (the
     fundamental) is isolated with a zero-padded FFT band filter, and its spectral
     peak is located precisely on a Hann-windowed spectrum. Long windows (16384
     samples, ~9 periods of A0) are used in the bass.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MIDI_MIN, MIDI_MAX = 21, 108  # A0 .. C8
ANALYSIS_LEN = 16384
PROGRESS_FILE = os.path.join(os.path.expanduser("~"), ".piano_tuner_progress.json")


# ----------------------------------------------------------------- note math
def note_name(midi):
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def key_number(midi):
    return midi - 20  # A0 = key 1, A4 = key 49, C8 = key 88


def parse_note(text):
    t = text.strip().upper().replace("♯", "#")
    if t.isdigit():
        k = int(t)
        if 1 <= k <= 88:
            return k + 20
        raise ValueError("key number must be 1..88")
    flats = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
    name, octave = t[:-1], t[-1]
    name = flats.get(name, name)
    if name not in NOTE_NAMES or not (octave.isdigit() or (octave == "-" and len(t) > 2)):
        raise ValueError(f"cannot parse note '{text}'")
    midi = (int(t[-1]) + 1) * 12 + NOTE_NAMES.index(name)
    if not MIDI_MIN <= midi <= MIDI_MAX:
        raise ValueError(f"note '{text}' is outside A0..C8")
    return midi


def et_freq(midi, a4=440.0):
    return a4 * 2.0 ** ((midi - 69) / 12.0)


# Average Railsback stretch (cents vs equal temperament), monotone cubic interpolation
RB_MIDI = np.array([21, 24, 28, 33, 36, 40, 45, 48, 52, 57, 60, 64, 69, 72, 76, 81, 84, 88, 93, 96, 100, 105, 108], float)
RB_CENTS = np.array([-18, -16, -13, -10, -8, -6, -4, -3, -2, -1, 0, 0, 0, 0, 1, 2, 3, 5, 8, 11, 15, 21, 25], float)


def _fritsch_carlson(x, y):
    n = len(x)
    d = np.diff(y) / np.diff(x)
    m = np.zeros(n)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        m[i] = 0.0 if d[i - 1] * d[i] <= 0 else (d[i - 1] + d[i]) / 2
    for i in range(n - 1):
        if d[i] == 0:
            m[i] = m[i + 1] = 0.0
            continue
        a, b = m[i] / d[i], m[i + 1] / d[i]
        s = a * a + b * b
        if s > 9:
            t = 3 / math.sqrt(s)
            m[i], m[i + 1] = t * a * d[i], t * b * d[i]
    return m


_RB_M = _fritsch_carlson(RB_MIDI, RB_CENTS)


def railsback_cents(midi):
    if midi <= RB_MIDI[0]:
        return float(RB_CENTS[0])
    if midi >= RB_MIDI[-1]:
        return float(RB_CENTS[-1])
    i = int(np.searchsorted(RB_MIDI, midi, side="right") - 1)
    h = RB_MIDI[i + 1] - RB_MIDI[i]
    t = (midi - RB_MIDI[i]) / h
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return float(h00 * RB_CENTS[i] + h10 * h * _RB_M[i] + h01 * RB_CENTS[i + 1] + h11 * h * _RB_M[i + 1])


def target_freq(midi, a4=440.0, curve="stretch"):
    return et_freq(midi, a4) * 2.0 ** (curve_cents(midi, curve) / 1200.0)


def cents_between(f, ref):
    return 1200.0 * math.log2(f / ref)


def nearest_midi(freq, a4=440.0, curve="stretch"):
    best, best_abs = MIDI_MIN, float("inf")
    for m in range(MIDI_MIN, MIDI_MAX + 1):
        c = abs(cents_between(freq, target_freq(m, a4, curve)))
        if c < best_abs:
            best, best_abs = m, c
    return best


# ----------------------------------------------------------------- DSP
def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def yin_detect(x, sr, fmin=25.0, fmax=4600.0, threshold=0.15):
    """YIN pitch estimate. Returns (freq, clarity) or None."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    w = n // 2
    tau_max = min(w - 1, int(sr / fmin))
    tau_min = max(2, int(sr / fmax))
    if tau_max <= tau_min + 2:
        return None
    # difference function d(tau) = sum_j (x[j] - x[j+tau])^2, j over the integration window
    d = np.zeros(tau_max + 2)
    taus = np.arange(tau_max + 2)
    head = x[:w]
    for t_ in range(1, tau_max + 2):
        diff = head - x[t_: t_ + w]
        d[t_] = np.dot(diff, diff)
    d = np.maximum(d, 0.0)
    cm = np.ones(tau_max + 2)
    running = np.cumsum(d[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        cm[1:] = np.where(running > 0, d[1:] * taus[1:] / running, 1.0)
    tau_est = -1
    tau = tau_min
    while tau <= tau_max:
        if cm[tau] < threshold:
            while tau + 1 <= tau_max and cm[tau + 1] < cm[tau]:
                tau += 1
            tau_est = tau
            break
        tau += 1
    if tau_est < 0:
        tau_est = tau_min + int(np.argmin(cm[tau_min: tau_max + 1]))
        if cm[tau_est] > 0.45:
            return None
    better = float(tau_est)
    if 1 < tau_est < tau_max + 1:
        s0, s1, s2 = cm[tau_est - 1], cm[tau_est], cm[tau_est + 1]
        denom = 2 * (2 * s1 - s2 - s0)
        if denom != 0:
            adj = (s2 - s0) / denom
            if abs(adj) < 1:
                better = tau_est + adj
    freq = sr / better
    if not (fmin * 0.9 <= freq <= fmax * 1.1):
        return None
    return freq, 1.0 - float(cm[tau_est])


def window_for(freq):
    if freq < 110:
        return 16384
    if freq < 250:
        return 8192
    if freq < 1000:
        return 4096
    return 2048


def isolate_fundamental(x, sr, f0):
    """Keep only the partial nearest f0 (pass-band 0.55..1.5 f0) via zero-padded FFT filtering."""
    n0 = len(x)
    n = 1 << int(math.ceil(math.log2(2 * n0)))
    off = (n - n0) // 2
    buf = np.zeros(n)
    buf[off: off + n0] = x - np.mean(x)
    spec = np.fft.rfft(buf)
    df = sr / n
    k = np.arange(len(spec))
    lo, hi, edge = 0.55 * f0 / df, 1.5 * f0 / df, max(1.0, 0.2 * f0 / df)
    g = np.ones_like(k, dtype=float)
    g[(k < lo - edge) | (k > hi + edge)] = 0.0
    rise = (k >= lo - edge) & (k < lo)
    g[rise] = 0.5 - 0.5 * np.cos(np.pi * (k[rise] - (lo - edge)) / edge)
    fall = (k > hi) & (k <= hi + edge)
    g[fall] = 0.5 + 0.5 * np.cos(np.pi * (k[fall] - hi) / edge)
    y = np.fft.irfft(spec * g, n)
    return y[off: off + n0]


def spectral_peak(y, sr, f0):
    """Frequency of the spectral peak near f0 (Hann window), ternary-search refined."""
    if HD_FAST:
        # zero-padded Hann spectrum (pad 16) + log-parabolic interpolation: same precision, ~100x faster
        mag, N = _spectrum_hd(y, HD_PAD)
        df = sr / N
        k0 = max(1, int(math.floor(f0 * 0.94 / df)))
        k1 = min(len(mag) - 2, int(math.ceil(f0 * 1.06 / df)))
        if k1 <= k0:
            return f0
        kb = k0 + int(np.argmax(mag[k0:k1 + 1]))
        return _parabolic_at(mag, kb, df)[0]
    n = len(y)
    yw = y * np.hanning(n)
    step = (sr / n) / 8.0

    def mag2(f):
        t = np.dot(yw, np.exp(-2j * np.pi * f * np.arange(n) / sr))
        return t.real * t.real + t.imag * t.imag

    grid = np.arange(f0 * 0.94, f0 * 1.06, step)
    idx = np.arange(n)
    # vectorised coarse scan
    mags = np.abs(np.exp(-2j * np.pi * np.outer(grid, idx) / sr) @ yw) ** 2
    bf = grid[int(np.argmax(mags))]
    a, b = bf - step, bf + step
    for _ in range(40):
        m1, m2 = a + (b - a) / 3, b - (b - a) / 3
        if mag2(m1) < mag2(m2):
            a = m1
        else:
            b = m2
    return (a + b) / 2


def detect_pitch(buf, sr, lock=None):
    """Full detector on the latest <=16384 samples. lock = (fmin, fmax) or None.
    Returns dict(freq, coarse, clarity) or None."""
    buf = np.asarray(buf, dtype=np.float64)
    L = len(buf)
    c_len = min(ANALYSIS_LEN if lock else 8192, L)
    if lock:
        coarse = yin_detect(buf[L - c_len:], sr, lock[0], lock[1])
    else:
        coarse = yin_detect(buf[L - c_len:], sr, 25.0, 4600.0)
    if coarse is None:
        return None
    f0 = coarse[0]

    def ratio_at(f):
        w = min(window_for(f), L)
        seg = buf[L - w:]
        iso = isolate_fundamental(seg, sr, f)
        return rms(iso) / (rms(seg) + 1e-12), iso

    ratio, iso = ratio_at(f0)
    # octave-down guard: almost no energy at f0 but plenty at 2*f0 -> coarse was an octave low
    if ratio < 0.05 and f0 * 2 < 4700 and (lock is None or f0 * 2 <= lock[1] * 1.05):
        r2, iso2 = ratio_at(f0 * 2)
        if r2 > 0.1:
            f0, ratio, iso = f0 * 2, r2, iso2
    freq = f0
    if ratio >= 0.06:
        pk = spectral_peak(iso, sr, f0)
        if abs(cents_between(pk, f0)) < 100:
            freq = pk
    return {"freq": freq, "coarse": coarse[0], "clarity": coarse[1]}



# ----------------------------------------------------------------- HD engine
#  - partial measurement (high-res Hann FFT + exact-DFT peak refinement)
#  - inharmonicity B fit (stiff-string model  f_n = n*f0*sqrt(1 + B n^2))
#  - B(k) curve from calibration samples + custom stretch curve
#  - HD pitch detection with multi-partial bass tracking
HD_SAMPLES = 32768
CAL_KEYS = [21, 29, 36, 45, 52, 60, 69, 77, 84]   # A0 F1 C2 A2 E3 C4 A4 F5 C6
B_MIN, B_MAX = 1e-5, 3e-2
PROFILE_FILE = os.path.join(os.path.expanduser("~"), ".piano_tuner_profile.json")

CUSTOM_CENTS = None   # list indexed by midi (21..108) of the calibrated piano, or None


def set_custom_curve(cents):
    global CUSTOM_CENTS
    CUSTOM_CENTS = cents


def curve_cents(midi, curve):
    if curve == "stretch":
        return railsback_cents(midi)
    if curve == "custom":
        return float(CUSTOM_CENTS[midi]) if CUSTOM_CENTS else railsback_cents(midi)
    return 0.0


def _hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))


def _windowed_seg(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) * _hann(len(x))


def _spectrum_hd(x, pad=4):
    n0 = len(x)
    N = 1
    while N < n0 * pad:
        N <<= 1
    spec = np.abs(np.fft.rfft(_windowed_seg(x), N))
    return spec, N


def _dft_mag_at(xw, sr, f):
    n = len(xw)
    t = np.dot(xw, np.exp(-2j * np.pi * f * np.arange(n) / sr))
    return float(abs(t))


def _refine_peak_dft(xw, sr, f_guess, half_width):
    a, b = f_guess - half_width, f_guess + half_width
    it = 0
    while it < 60 and (b - a) > f_guess * 1e-9:
        m1, m2 = a + (b - a) / 3, b - (b - a) / 3
        if _dft_mag_at(xw, sr, m1) < _dft_mag_at(xw, sr, m2):
            a = m1
        else:
            b = m2
        it += 1
    f = (a + b) / 2
    return f, _dft_mag_at(xw, sr, f)


def _parabolic_at(mag, k, df):
    a, b, c = (math.log(mag[k - 1] + 1e-30), math.log(mag[k] + 1e-30), math.log(mag[k + 1] + 1e-30))
    den = a - 2 * b + c
    q = 0.5 * (a - c) / den if den != 0 else 0.0
    if not math.isfinite(q) or abs(q) > 1:
        q = 0.0
    return (k + q) * df, float(mag[k])


def _peak_in_range_hd(sp, xw, sr, flo, fhi):
    mag, N = sp
    if HD_FAST:
        df = sr / N
        k0 = max(1, int(math.floor(flo / df)))
        k1 = min(len(mag) - 2, int(math.ceil(fhi / df)))
        kb, best = -1, 0.0
        for k in range(k0, k1 + 1):
            if mag[k] > best and mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1]:
                best, kb = mag[k], k
        return _parabolic_at(mag, kb, df) if kb >= 0 else None
    df = sr / N
    k0 = max(1, int(math.floor(flo / df)))
    k1 = min(len(mag) - 2, int(math.ceil(fhi / df)))
    kb, best = -1, 0.0
    for k in range(k0, k1 + 1):
        if mag[k] > best and mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1]:
            best, kb = mag[k], k
    if kb < 0:
        return None
    a, b, c = (math.log(mag[kb - 1] + 1e-30), math.log(mag[kb] + 1e-30), math.log(mag[kb + 1] + 1e-30))
    den = a - 2 * b + c
    p = 0.5 * (a - c) / den if den != 0 else 0.0
    if not math.isfinite(p) or abs(p) > 1:
        p = 0.0
    return _refine_peak_dft(xw, sr, (kb + p) * df, df * 0.75)


def _median(a):
    return float(np.median(a)) if len(a) else float("nan")


def _band_mag_spec(sp, sr, f, cents):
    mag, N = sp
    df = sr / N
    lo = f * 2 ** (-cents / 1200)
    hi = f * 2 ** (cents / 1200)
    k0 = max(0, int(math.floor(lo / df)))
    k1 = min(len(mag) - 1, int(math.ceil(hi / df)))
    return float(mag[k0:k1 + 1].max()) if k1 >= k0 else 0.0


def _band_mag(xw, sr, f, cents, steps=6):
    best = 0.0
    for i in range(-steps, steps + 1):
        m = _dft_mag_at(xw, sr, f * 2 ** ((i / steps) * cents / 1200))
        if m > best:
            best = m
    return best


def hd_window_for(f):
    if f < 140:
        return 32768
    if f < 300:
        return 16384
    if f < 1200:
        return 8192
    return 4096


HD_FAST = True          # padded-FFT parabolic peaks (fast, same accuracy) instead of iterative DFT refinement
HD_PAD = 16


def measure_partials(x, sr, f1est, max_n=8, b_guess=3e-4):
    sp = _spectrum_hd(x, HD_PAD if HD_FAST else 4)
    xw = _windowed_seg(x)
    out = []
    for n in range(1, max_n + 1):
        pred = n * f1est * math.sqrt((1 + b_guess * n * n) / (1 + b_guess))
        if pred > sr / 2 * 0.95:
            break
        tol = min(0.035 * pred + 0.5, 0.3 * f1est)
        pk = _peak_in_range_hd(sp, xw, sr, pred - tol, pred + tol)
        out.append({"n": n, "f": pk[0], "mag": pk[1]} if pk else None)
    mx = max([p["mag"] for p in out if p] + [1e-30])
    for p in out:
        if p:
            p["rel"] = p["mag"] / mx
    return out


def fit_inharmonicity(partials, min_rel=0.02):
    """Robust fit: (f_n/n)^2 = f0^2 + f0^2 B n^2. Theil-Sen median slope, then weighted LS on inliers."""
    pts = [{"n": p["n"], "x": p["n"] ** 2, "y": (p["f"] / p["n"]) ** 2, "mag": p["mag"]}
           for p in partials if p and p["rel"] >= min_rel]
    if len(pts) < 3:
        return None
    slopes = [(pts[j]["y"] - pts[i]["y"]) / (pts[j]["x"] - pts[i]["x"])
              for i in range(len(pts)) for j in range(i + 1, len(pts))]
    slope = _median(slopes)
    intercept = _median([p["y"] - slope * p["x"] for p in pts])
    if not intercept > 0:
        return None

    def wls(ps):
        w = np.array([p["mag"] for p in ps])
        x = np.array([p["x"] for p in ps])
        y = np.array([p["y"] for p in ps])
        sw, sx, sy = w.sum(), (w * x).sum(), (w * y).sum()
        sxx, sxy = (w * x * x).sum(), (w * x * y).sum()
        den = sw * sxx - sx * sx
        s = (sw * sxy - sx * sy) / den
        return s, (sy - s * sx) / sw

    fit = wls(pts)
    res = [abs(p["y"] - (fit[1] + fit[0] * p["x"])) / p["y"] for p in pts]
    mr = _median(res)
    inl = [p for p, r in zip(pts, res) if r <= max(3 * mr, 2e-5)]
    if 3 <= len(inl) < len(pts):
        fit = wls(inl)
    if not fit[1] > 0:
        return None
    return {"B": fit[0] / fit[1], "f1": math.sqrt(fit[1] + fit[0]), "f0": math.sqrt(fit[1]),
            "used": len(inl), "partials": [p["n"] for p in pts]}


def typical_b(m):
    """Typical acoustic-piano B(m), used until the piano is calibrated."""
    bass = 1.0e-4 * 2 ** (max(0, 40 - m) / 24)
    treb = 1.25e-4 * 2 ** (max(0, m - 40) / 9.5)
    return (bass ** 3 + treb ** 3) ** (1 / 3)


def _clamp_b(b):
    return max(B_MIN, min(B_MAX, b))


def _mono_interp(xs, ys, m):
    tg = _fritsch_carlson(np.asarray(xs, float), np.asarray(ys, float))
    i = 0
    while xs[i + 1] < m:
        i += 1
    h = xs[i + 1] - xs[i]
    t = (m - xs[i]) / h
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * ys[i] + h10 * h * tg[i] + h01 * ys[i + 1] + h11 * h * tg[i + 1]


def build_b_curve(samples):
    """Smooth B(k) for all 88 keys from calibration samples [{'midi', 'B'}]. Indexed by midi."""
    pts = sorted(({"m": int(s["midi"]), "y": math.log(_clamp_b(float(s["B"])))}
                  for s in samples if s and s.get("B") is not None and math.isfinite(float(s["B"])) and float(s["B"]) > 0),
                 key=lambda p: p["m"])
    curve = [0.0] * 109
    if not pts:
        for m in range(21, 109):
            curve[m] = typical_b(m)
        return curve
    if len(pts) == 1:
        k = math.exp(pts[0]["y"]) / typical_b(pts[0]["m"])
        for m in range(21, 109):
            curve[m] = _clamp_b(typical_b(m) * k)
        return curve
    xs = [p["m"] for p in pts]
    ys = [p["y"] for p in pts]
    n = len(xs)
    for m in range(21, 109):
        if m <= xs[0]:
            y = ys[0] + math.log(typical_b(m) / typical_b(xs[0]))
        elif m >= xs[n - 1]:
            y = ys[n - 1] + math.log(typical_b(m) / typical_b(xs[n - 1]))
        else:
            y = _mono_interp(xs, ys, m)
        curve[m] = _clamp_b(math.exp(y))
    return curve


def partial_freq(f1, B, n):
    """nth partial of a string whose fundamental (1st partial) is f1."""
    return n * f1 * math.sqrt((1 + B * n * n) / (1 + B))


def build_custom_stretch(b_curve, a4=440.0):
    """Custom stretch (cents vs ET, indexed by midi) by octave partial matching, anchored at A4.
    C4..B4 = equal temperament. Octave type by upper note: 6:3 (U <= E3), 4:2 (U <= F5), 2:1 above."""
    B = lambda m: b_curve[m] or typical_b(m)
    et = lambda m: et_freq(m, a4)
    f1 = [0.0] * 109
    for m in range(60, 72):
        f1[m] = et(m)
    pairs = lambda U: [(6, 3)] if U <= 52 else ([(4, 2)] if U <= 77 else [(2, 1)])
    for L in range(60, 97):
        U = L + 12
        f1[U] = 2 ** (sum(math.log2(partial_freq(f1[L], B(L), a) / partial_freq(1, B(U), b)) for a, b in pairs(U)) / len(pairs(U)))
    for U in range(71, 32, -1):
        L = U - 12
        f1[L] = 2 ** (sum(math.log2(partial_freq(f1[U], B(U), b) / partial_freq(1, B(L), a)) for a, b in pairs(U)) / len(pairs(U)))
    return [0.0] + [0.0] * 20 + [1200 * math.log2(f1[m] / et(m)) for m in range(21, 109)]


def _octave_fix_missing_fundamental(x, sr, fc):
    if fc > 150 or fc / 2 < 24:
        return fc
    if HD_FAST:
        sp = _spectrum_hd(x, HD_PAD)
        even = max(_band_mag_spec(sp, sr, fc, 40), _band_mag_spec(sp, sr, 2 * fc, 40))
        odd = max(_band_mag_spec(sp, sr, 1.5 * fc, 40), _band_mag_spec(sp, sr, 2.5 * fc, 40))
    else:
        xw = _windowed_seg(x)
        even = max(_band_mag(xw, sr, fc, 40), _band_mag(xw, sr, 2 * fc, 40))
        odd = max(_band_mag(xw, sr, 1.5 * fc, 40), _band_mag(xw, sr, 2.5 * fc, 40))
    return fc / 2 if odd > 0.2 * even else fc


def _detect_pitch_from_coarse(buf, sr, lock, fc):
    L = len(buf)
    f0 = fc

    def ratio_at(f):
        w = min(window_for(f), L)
        seg = buf[L - w:]
        iso = isolate_fundamental(seg, sr, f)
        return rms(iso) / (rms(seg) + 1e-12), iso

    ratio, iso = ratio_at(f0)
    if ratio < 0.05 and f0 * 2 < 4700 and (lock is None or f0 * 2 <= lock[1] * 1.05):
        r2, iso2 = ratio_at(f0 * 2)
        if r2 > 0.1:
            f0, ratio, iso = f0 * 2, r2, iso2
    freq, method = f0, "coarse"
    if ratio >= 0.06:
        pk = spectral_peak(iso, sr, f0)
        if abs(cents_between(pk, f0)) < 100:
            freq, method = pk, "peak"
    return {"freq": freq, "method": method, "ratio": ratio}


def _spectral_fundamental_rescue(x, sr, lock):
    mag, N = _spectrum_hd(x, 4)
    df = sr / N
    mx = float(mag[1:].max()) if len(mag) > 1 else 0.0
    peaks = []
    f_lo = lock[0] if lock else 200
    f_hi = lock[1] if lock else 4700
    for k in range(2, len(mag) - 2):
        f = k * df
        if f < min(f_lo, 200) * 0.9 or f > min(sr / 2 * 0.95, 6000):
            continue
        if (mag[k] > 0.08 * mx and mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1]
                and mag[k] >= mag[k - 2] and mag[k] >= mag[k + 2]):
            a, b, c = (math.log(mag[k - 1] + 1e-30), math.log(mag[k] + 1e-30), math.log(mag[k + 1] + 1e-30))
            den = a - 2 * b + c
            pp = 0.5 * (a - c) / den if den != 0 else 0.0
            if not math.isfinite(pp) or abs(pp) > 1:
                pp = 0.0
            peaks.append(((k + pp) * df, float(mag[k])))
    if not peaks:
        return None
    cands = []
    for pf, _ in peaks:
        for n in range(1, 5):
            f = pf / n
            if f_lo * 0.97 <= f <= f_hi * 1.03:
                cands.append(f)
    best = None
    for f in cands:
        score = 0.0
        for n in range(1, 7):
            target = n * f
            best_rel = 0.0
            for pf, pm in peaks:
                rel = pm / mx
                if abs(pf / target - 1) < 0.03 + 0.004 * n:
                    best_rel = max(best_rel, rel)
            score += best_rel
        score += 0.5 * max([pm / mx for pf, pm in peaks if abs(pf / f - 1) < 0.03] + [0.0])
        if not best or score > best[1] + 0.15 or (score > best[1] - 0.15 and f < best[0] * 0.97):
            if not best or score > best[1] - 0.15:
                if not best or score > best[1] + 0.15 or f < best[0]:
                    best = (f, score)
    return best[0] if best else None


def detect_pitch_hd(buf, sr, lock=None, b_at=None, lock_midi=None):
    """HD detector. buf: latest samples (up to 32768). lock: (fmin, fmax) or None. b_at(midi) -> B.
    Returns dict(freq, coarse, clarity, partials, method, B, midi_guess) or None."""
    b_at = b_at or typical_b
    buf = np.asarray(buf, dtype=np.float64)
    L = len(buf)
    c_len = min(16384 if lock else 8192, L)
    if lock:
        coarse = yin_detect(buf[L - c_len:], sr, lock[0], lock[1], threshold=0.2)
    else:
        coarse = yin_detect(buf[L - c_len:], sr, 25.0, 4600.0)
    if coarse is None:
        return None
    fc = coarse[0]
    w_len = min(hd_window_for(min(fc, 200)), L)
    if not lock or lock[0] < 150:
        fc = _octave_fix_missing_fundamental(buf[L - w_len:], sr, fc)
    base = _detect_pitch_from_coarse(buf, sr, lock, fc)
    midi_guess = lock_midi if (lock and lock_midi) else nearest_midi(fc, 440.0, "et")
    bass = fc < 70 and midi_guess <= 36
    if (not base or base["ratio"] < 0.05) and not (fc < 150):
        rescued = _spectral_fundamental_rescue(buf[L - min(8192, L):], sr, lock)
        if rescued:
            fc = rescued
            base = _detect_pitch_from_coarse(buf, sr, lock, fc)
    freq = base["freq"] if base else fc
    method = base["method"] if base else "coarse"
    B = b_at(midi_guess)
    wl = min(hd_window_for(fc), L)
    parts = measure_partials(buf[L - wl:], sr, fc, 8, B)
    partials = len([p for p in parts if p and p["rel"] >= 0.03])
    if bass:
        m1 = parts[0]["mag"] if parts[0] else 0.0
        ref = max((parts[i]["mag"] if len(parts) > i and parts[i] else 0.0) for i in (1, 2, 3))
        p1weak = m1 < 0.25 * ref
        octave_fixed = abs(cents_between(fc, coarse[0])) > 600
        if p1weak or octave_fixed or not base or base["method"] != "peak":
            ests = []
            for n in range(2, 7):
                p = parts[n - 1] if len(parts) >= n else None
                if not p or p["rel"] < 0.03:
                    continue
                f1n = p["f"] / partial_freq(1, B, n)
                if abs(cents_between(f1n, fc)) < 80:
                    ests.append(f1n)
            if len(ests) >= 2:
                freq, method = _median(ests), "multi"
    return {"freq": freq, "coarse": coarse[0], "clarity": coarse[1], "partials": partials,
            "method": method, "B": B, "midi_guess": midi_guess}


def analyse_calibration_note(buf, sr, expected_f):
    """Capture one calibration note: returns dict(B, f1, used, partials) or None."""
    buf = np.asarray(buf, dtype=np.float64)
    L = len(buf)
    wl = min(32768 if expected_f < 300 else (16384 if expected_f < 1200 else 8192), L)
    seg = buf[L - wl:]
    parts = measure_partials(seg, sr, expected_f, 8, 3e-4)
    fit = fit_inharmonicity(parts, 0.03)
    if fit and fit["B"] > 0:
        parts = measure_partials(seg, sr, fit["f1"], 8, fit["B"])
        fit = fit_inharmonicity(parts, 0.03) or fit
    if not fit:
        return None
    return {"B": fit["B"], "f1": fit["f1"], "used": fit["used"],
            "partials": [{"n": p["n"], "f": p["f"], "rel": p["rel"]} if p else None for p in parts]}


# ----------------------------------------------------------------- calibration profile
def validate_profile(p):
    if not isinstance(p, dict) or not isinstance(p.get("samples"), list):
        return None
    samples = []
    for s in p["samples"]:
        try:
            m, B = int(s["midi"]), float(s["B"])
        except Exception:
            continue
        if 21 <= m <= 108 and math.isfinite(B) and B > 0:
            samples.append({"midi": m, "B": B, "f1": s.get("f1"), "partials": s.get("partials")})
    if not samples:
        return None
    return {"version": 1, "name": p.get("name") if isinstance(p.get("name"), str) else "My Piano",
            "created": p.get("created") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "samples": samples}


def load_profile(path=PROFILE_FILE):
    try:
        with open(path) as f:
            return validate_profile(json.load(f))
    except Exception:
        return None


def save_profile(profile, path=PROFILE_FILE):
    with open(path, "w") as f:
        json.dump(profile, f, indent=2)


# ----------------------------------------------------------------- progress
def load_progress():
    try:
        with open(PROGRESS_FILE) as f:
            return set(int(m) for m in json.load(f) if MIDI_MIN <= int(m) <= MIDI_MAX)
    except Exception:
        return set()


def save_progress(tuned):
    try:
        with open(PROGRESS_FILE, "w") as f:
            json.dump(sorted(tuned), f)
    except Exception:
        pass


# ----------------------------------------------------------------- keyboard (non-blocking)
class KeyReader:
    def __enter__(self):
        self.win = os.name == "nt"
        if not self.win and sys.stdin.isatty():
            import termios, tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *a):
        if not self.win and hasattr(self, "old"):
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self):
        if self.win:
            import msvcrt
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    return {"K": "LEFT", "M": "RIGHT"}.get(code)
                return ch
            return None
        import select
        if not sys.stdin.isatty():
            return None
        if select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                if select.select([sys.stdin], [], [], 0.02)[0] and sys.stdin.read(1) == "[":
                    c = sys.stdin.read(1)
                    return {"D": "LEFT", "C": "RIGHT"}.get(c)
                return None
            return ch
        return None


# ----------------------------------------------------------------- reference tone
class Tone:
    def __init__(self, sd):
        self.sd = sd
        self.stream = None
        self.freq = 440.0
        self.phase = 0.0

    def _cb(self, outdata, frames, time_info, status):
        sr = self.stream.samplerate
        t = self.phase + np.arange(frames) * 2 * np.pi * self.freq / sr
        outdata[:, 0] = 0.2 * np.sin(t)
        self.phase = (t[-1] + 2 * np.pi * self.freq / sr) % (2 * np.pi)

    def start(self, freq):
        self.freq = freq
        if self.stream is None:
            self.stream = self.sd.OutputStream(channels=1, callback=self._cb)
            self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None



# ----------------------------------------------------------------- display
def meter_line(cents, width=51):
    mid = width // 2
    cells = ["-"] * width
    for c in range(-50, 51, 10):
        cells[mid + int(round(c / 50 * mid))] = "+" if c else "|"
    if cents is not None:
        pos = mid + int(round(max(-50, min(50, cents)) / 50 * mid))
        cells[pos] = "#"
    return "-50 " + "".join(cells) + " +50"


def fine_bar(cents, phase, width=61):
    """Fine +/-5 cent strobe-style bar: bands drift right when sharp, left when flat,
    slower as the pitch approaches the target, and stand still at 0.0 cents."""
    mid = width // 2
    period = 6
    cells = []
    for i in range(width):
        band = int(math.floor((i - phase) / (period / 2))) % 2 == 0
        cells.append("=" if band else " ")
    for c in range(-5, 6):
        pos = mid + int(round(c / 5 * mid))
        if 0 <= pos < width and cells[pos] == " ":
            cells[pos] = "."
    cells[mid] = "|"
    if cents is not None:
        pos = mid + int(round(max(-5, min(5, cents)) / 5 * mid))
        cells[pos] = "#" if abs(cents) >= 0.05 else "@"
    state = ""
    if cents is not None:
        state = "  LOCKED" if abs(cents) < 0.15 else ("  ->" if cents > 0 else "  <-")
    return " -5 " + "".join(cells) + " +5 " + state


def fmt_cents(c):
    return f"{c:+.1f} c"


CURVE_NAMES = {"stretch": "Railsback stretch", "et": "Equal temperament", "custom": "Custom (My Piano)"}


def _curve_order(has_profile):
    return ["stretch", "et", "custom"] if has_profile else ["stretch", "et"]


class MicRing:
    """Keeps the latest HD_SAMPLES samples from the input stream."""

    def __init__(self, sd, device=None, samplerate=None):
        self.sd = sd
        self.ring = np.zeros(HD_SAMPLES)
        self.lock = threading.Lock()
        self.stream = sd.InputStream(channels=1, samplerate=samplerate, blocksize=1024,
                                     device=device, callback=self._cb)
        self.stream.start()
        self.sr = self.stream.samplerate

    def _cb(self, indata, frames, time_info, status):
        x = indata[:, 0]
        with self.lock:
            if frames >= HD_SAMPLES:
                self.ring = x[-HD_SAMPLES:].copy()
            else:
                self.ring = np.concatenate([self.ring[frames:], x])

    def read(self):
        with self.lock:
            return self.ring.copy()

    def close(self):
        self.stream.stop()
        self.stream.close()


def run(args):
    try:
        import sounddevice as sd
    except Exception as e:  # PortAudio missing etc.
        print("Could not load sounddevice/PortAudio:", e)
        print("Install with:  pip install numpy sounddevice   (Linux also: sudo apt install libportaudio2)")
        return 1

    profile_path = args.profile or PROFILE_FILE
    profile = load_profile(profile_path)
    b_curve = build_b_curve(profile["samples"]) if profile else None
    if profile:
        set_custom_curve(build_custom_stretch(b_curve, args.a4))
    curve = "et" if args.et else ("custom" if (args.custom and profile) else "stretch")
    state = {
        "a4": args.a4,
        "curve": curve,
        "mode": "lock" if args.lock else "auto",
        "lock": parse_note(args.lock) if args.lock else 69,
        "gate_db": args.gate,
        "tuned": load_progress(),
    }
    try:
        mic = MicRing(sd, args.device, args.samplerate)
    except Exception as e:
        print("Could not open the microphone:", e)
        print("Try --list-devices and then --device N.")
        return 1
    sr = mic.sr
    tone = Tone(sd)

    hist, smooth, last_good = [], None, 0.0
    last_midi = None
    stab = []
    phase = 0.0
    last_draw = time.time()
    last_result = None
    use_color = sys.stdout.isatty() and os.name != "nt" or os.environ.get("WT_SESSION")

    def color(txt, code):
        return f"\x1b[{code}m{txt}\x1b[0m" if use_color else txt

    def b_at(m):
        return b_curve[m] if b_curve else typical_b(m)

    print("\x1b[2J", end="")
    try:
        with KeyReader() as keys:
            while True:
                key = keys.get()
                cur = state["lock"] if state["mode"] == "lock" else (last_midi if last_midi is not None else state["lock"])
                if key in ("q", "Q", "\x03"):
                    break
                elif key in ("LEFT", ","):
                    state["lock"], state["mode"] = max(MIDI_MIN, cur - 1), "lock"; smooth, hist, stab = None, [], []
                elif key in ("RIGHT", "."):
                    state["lock"], state["mode"] = min(MIDI_MAX, cur + 1), "lock"; smooth, hist, stab = None, [], []
                elif key == "[":
                    state["lock"], state["mode"] = max(MIDI_MIN, cur - 12), "lock"; smooth, hist, stab = None, [], []
                elif key == "]":
                    state["lock"], state["mode"] = min(MIDI_MAX, cur + 12), "lock"; smooth, hist, stab = None, [], []
                elif key in ("l", "L"):
                    if state["mode"] == "lock":
                        state["mode"] = "auto"
                    else:
                        state["lock"], state["mode"] = cur, "lock"
                    smooth, hist, stab = None, [], []
                elif key in ("s", "S"):
                    order = _curve_order(profile is not None)
                    state["curve"] = order[(order.index(state["curve"]) + 1) % len(order)] if state["curve"] in order else "stretch"
                elif key in ("c", "C"):
                    tone.stop()
                    print("\x1b[2J\x1b[H", end="")
                    newp = calibrate_interactive(mic, state["a4"], state["gate_db"], keys, profile_path, profile)
                    if newp:
                        profile = newp
                        b_curve = build_b_curve(profile["samples"])
                        set_custom_curve(build_custom_stretch(b_curve, state["a4"]))
                        state["curve"] = "custom"
                    smooth, hist, stab = None, [], []
                    print("\x1b[2J", end="")
                elif key in ("m", "M"):
                    if last_midi is not None or state["mode"] == "lock":
                        m = state["lock"] if state["mode"] == "lock" else last_midi
                        state["tuned"] ^= {m}
                        save_progress(state["tuned"])
                elif key in ("t", "T"):
                    if tone.stream is None:
                        m = state["lock"] if state["mode"] == "lock" else (last_midi or 69)
                        tone.start(target_freq(m, state["a4"], state["curve"]))
                    else:
                        tone.stop()
                elif key in ("+", "="):
                    state["a4"] = min(450.0, state["a4"] + 0.5)
                elif key == "-":
                    state["a4"] = max(430.0, state["a4"] - 0.5)
                if profile and abs(state["a4"] - getattr(run, "_a4_built", args.a4)) > 1e-9:
                    set_custom_curve(build_custom_stretch(b_curve, state["a4"]))
                    run._a4_built = state["a4"]
                if tone.stream is not None:
                    m = state["lock"] if state["mode"] == "lock" else (last_midi or 69)
                    tone.freq = target_freq(m, state["a4"], state["curve"])

                buf = mic.read()
                level_db = 20 * math.log10(rms(buf[-2048:]) + 1e-12)
                result = None
                if level_db > state["gate_db"]:
                    if state["mode"] == "lock":
                        tf = target_freq(state["lock"], state["a4"], state["curve"])
                        result = detect_pitch_hd(buf, sr, (tf * 2 ** (-5.5 / 12), tf * 2 ** (5.5 / 12)), b_at, state["lock"])
                        if result and abs(cents_between(result["freq"], tf)) > 560:
                            result = None
                    else:
                        result = detect_pitch_hd(buf, sr, None, b_at)
                    if result and result["clarity"] < 0.5:
                        result = None
                now = time.time()
                if result:
                    last_result = result
                    hist.append(result["freq"])
                    hist = hist[-5:]
                    med = float(np.median(hist))
                    if smooth is None or abs(cents_between(med, smooth)) > 60:
                        smooth = med
                        stab = []
                    else:
                        smooth = 0.7 * smooth + 0.3 * med
                    stab.append(result["freq"])
                    stab = stab[-12:]
                    last_good = now
                elif now - last_good > 0.7:
                    smooth, hist, stab, last_result = None, [], [], None

                dt = now - last_draw
                last_draw = now
                lines = []
                curve_name = CURVE_NAMES[state["curve"]]
                mode_name = f"LOCKED to {note_name(state['lock'])}" if state["mode"] == "lock" else "AUTO-detect"
                lines.append(f" Piano Tuner HD   A4={state['a4']:.1f} Hz   {curve_name}   {mode_name}   "
                             f"tuned {len(state['tuned'])}/88   input {level_db:5.1f} dB")
                lines.append("-" * 78)
                c = None
                midi = None
                if smooth is not None:
                    midi = state["lock"] if state["mode"] == "lock" else nearest_midi(smooth, state["a4"], state["curve"])
                    last_midi = midi
                    tgt = target_freq(midi, state["a4"], state["curve"])
                    c = cents_between(smooth, tgt)
                    mark = " [tuned]" if midi in state["tuned"] else ""
                    lines.append(f"   Note: {note_name(midi):<4} (key #{key_number(midi)}){mark}")
                    lines.append(f"   Detected: {smooth:9.3f} Hz    Target: {tgt:9.3f} Hz    "
                                 f"Curve offset: {fmt_cents(curve_cents(midi, state['curve']))}")
                    cs = color(f"{c:+.1f} cents", "32" if abs(c) <= 1 else "33" if abs(c) <= 10 else "31")
                    status = "IN TUNE" if abs(c) <= 1 else ("SHARP - tune down" if c > 0 else "FLAT - tune up")
                    lines.append(f"   Offset: {cs}    {status}")
                    lines.append("   " + meter_line(c))
                else:
                    if state["mode"] == "lock":
                        m = state["lock"]
                        midi = m
                        lines.append(f"   Note: {note_name(m):<4} (key #{key_number(m)})   Target: "
                                     f"{target_freq(m, state['a4'], state['curve']):.2f} Hz")
                    else:
                        lines.append("   Note: --")
                    lines.append("   Listening... play a note" if level_db > state["gate_db"] else "   (quiet)")
                    lines.append("")
                    lines.append("   " + meter_line(None))
                if c is not None:
                    phase = (phase + c * 0.35 * min(dt, 0.2) * 10) % 6
                lines.append("   fine" + fine_bar(c, phase))
                # HD info readout
                if midi is not None:
                    bsrc = "measured" if b_curve else "typical"
                    info = f"   HD: curve {curve_name} | B({note_name(midi)}) = {b_at(midi):.5f} ({bsrc})"
                    if smooth is not None and last_result:
                        if len(stab) >= 3:
                            cs_ = [cents_between(v, float(np.median(stab))) for v in stab]
                            spread = float(np.std(cs_))
                            stab_txt = f"steady (+/-{spread:.2f} c)" if spread < 0.5 else f"unsteady (+/-{spread:.2f} c)"
                        else:
                            stab_txt = "settling"
                        meth = {"multi": "multi-partial bass", "peak": "fundamental"}.get(last_result["method"], last_result["method"])
                        info += f" | partials {last_result['partials']} | stability {stab_txt} | tracking {meth}"
                    lines.append(info)
                else:
                    lines.append(f"   HD: curve {curve_name}")
                lines.append("-" * 78)
                lines.append(" <-/-> step key   [ ] octave   l lock/auto   s cycle curve   c calibrate my piano")
                lines.append(" m mark tuned   t reference tone   +/- A4   q quit" + ("   (tone ON)" if tone.stream else "")
                             + ("" if profile else "   (no piano profile yet)"))
                sys.stdout.write("\x1b[H" + "\n".join(l.ljust(110) for l in lines) + "\n")
                sys.stdout.flush()
                time.sleep(0.06)
    except KeyboardInterrupt:
        pass
    finally:
        tone.stop()
        mic.close()
        print()
    return 0


# ----------------------------------------------------------------- calibration
def calibrate_interactive(mic, a4, gate_db, keys, profile_path, existing=None):
    """Interactive 'Calibrate My Piano'. Returns the saved profile, or None if cancelled."""
    sr = mic.sr
    results = {}
    if existing:
        for s in existing["samples"]:
            if s["midi"] in CAL_KEYS:
                results[s["midi"]] = {"B": s["B"], "f1": s.get("f1"), "partials": s.get("partials")}
    skipped = set()
    idx = 0
    cand_since, last_seen, cooldown = None, 0.0, 0.0
    status = "Strike the highlighted key and let it ring."
    print("\x1b[2J", end="")
    while True:
        m = CAL_KEYS[idx]
        key = keys.get()
        if key in ("q", "Q", "\x03", "\x1b"):
            return None
        elif key in ("s", "S", "RIGHT", "."):
            skipped.add(m)
            idx = (idx + 1) % len(CAL_KEYS)
            cand_since = None
            status = f"Skipped {note_name(m)}."
        elif key in ("p", "P", "LEFT", ","):
            idx = (idx - 1) % len(CAL_KEYS)
            cand_since = None
        elif key in ("r", "R"):
            results.pop(m, None)
            cand_since, cooldown = None, 0.0
            status = f"Re-strike {note_name(m)}."
        elif key == " ":
            a = analyse_calibration_note(mic.read(), sr, et_freq(m, a4))
            if a and 0 < a["B"] <= 0.05 and a["used"] >= 3:
                results[m] = {"B": a["B"], "f1": a["f1"], "partials": [{"n": p["n"], "f": round(p["f"], 3)} for p in a["partials"] if p]}
                skipped.discard(m)
                status = f"Captured {note_name(m)}: B = {a['B']:.6f}"
                nxt = [j for j in range(len(CAL_KEYS)) if CAL_KEYS[j] not in results]
                if nxt:
                    idx = nxt[0]
            else:
                status = f"Couldn't measure {note_name(m)} cleanly. Strike it again, a bit louder."
        elif key in ("b", "B", "\r", "\n"):
            if len(results) < 2:
                status = "Measure at least 2 sample keys before building the curve."
            else:
                samples = [dict(midi=k, **results[k]) for k in sorted(results)]
                prof = {"version": 1, "name": "My Piano", "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "samples": samples}
                try:
                    save_profile(prof, profile_path)
                    saved = f"saved to {profile_path}"
                except Exception as e:
                    saved = f"could not save ({e})"
                print(f"\nCustom curve built from {len(samples)} keys, {saved}.")
                return prof

        buf = mic.read()
        level_db = 20 * math.log10(rms(buf[-2048:]) + 1e-12)
        result = None
        if level_db > gate_db:
            result = detect_pitch_hd(buf, sr, None)
            if result and result["clarity"] < 0.5:
                result = None
        now = time.time()
        if now >= cooldown and m not in results:
            expected = et_freq(m, a4)
            if not result:
                if now - last_seen > 0.4:
                    cand_since = None
            else:
                last_seen = now
                if abs(cents_between(result["freq"], expected)) > 60:
                    near = nearest_midi(result["freq"], a4, "et")
                    if near != m:
                        status = f"Hearing {note_name(near)} - please strike {note_name(m)}."
                    cand_since = None
                elif cand_since is None:
                    cand_since = now
                    status = f"Hearing {note_name(m)}... hold on."
                elif now - cand_since > 0.7:
                    a = analyse_calibration_note(buf, sr, expected)
                    cand_since = None
                    if a and 0 < a["B"] <= 0.05 and a["used"] >= 3:
                        results[m] = {"B": a["B"], "f1": a["f1"],
                                      "partials": [{"n": p["n"], "f": round(p["f"], 3)} for p in a["partials"] if p]}
                        skipped.discard(m)
                        cooldown = now + 1.5
                        nxt = None
                        for k in range(1, len(CAL_KEYS) + 1):
                            j = (idx + k) % len(CAL_KEYS)
                            if CAL_KEYS[j] not in results:
                                nxt = j
                                break
                        status = f"Captured {note_name(m)}: B = {a['B']:.6f} from {a['used']} partials."
                        if nxt is not None:
                            idx = nxt
                            status += f" Now strike {note_name(CAL_KEYS[idx])}."
                        else:
                            status += " All sample keys measured - press b to build the curve."
                    else:
                        status = f"Couldn't measure {note_name(m)} cleanly. Strike it again."

        lines = [" Calibrate My Piano  (High-Definition)", "-" * 78,
                 " Strike each sample key and let it ring; it is captured automatically.", ""]
        row = []
        for j, k in enumerate(CAL_KEYS):
            tag = f"{results[k]['B']:.6f}" if k in results else ("skip" if k in skipped else "----")
            cell = f"{note_name(k)}:{tag}"
            row.append(f"[{cell}]" if j == idx else f" {cell} ")
        lines.append("  " + "  ".join(row[:5]))
        lines.append("  " + "  ".join(row[5:]))
        lines += ["", f" Current key: {note_name(m)}  (expect ~{et_freq(m, a4):.2f} Hz)   input {level_db:5.1f} dB",
                  " " + status, "", "-" * 78,
                  " space capture now   r re-strike   s skip   <-/-> previous/next   b build+save   q cancel"]
        if len(results) >= 2:
            bc = build_b_curve([{"midi": k, "B": results[k]["B"]} for k in results])
            st = build_custom_stretch(bc, a4)
            lines.append(" preview custom stretch: " + "  ".join(f"{note_name(k)}:{st[k]:+.1f}" for k in (21, 36, 48, 60, 69, 84, 96, 108)))
        sys.stdout.write("\x1b[H" + "\n".join(l.ljust(110) for l in lines) + "\n")
        sys.stdout.flush()
        time.sleep(0.06)


def run_calibration(args):
    try:
        import sounddevice as sd
    except Exception as e:
        print("Could not load sounddevice/PortAudio:", e)
        return 1
    try:
        mic = MicRing(sd, args.device, args.samplerate)
    except Exception as e:
        print("Could not open the microphone:", e)
        return 1
    path = args.profile or PROFILE_FILE
    try:
        with KeyReader() as keys:
            prof = calibrate_interactive(mic, args.a4, args.gate, keys, path, load_profile(path))
    finally:
        mic.close()
    print("Calibration saved." if prof else "Calibration cancelled.")
    return 0


# ----------------------------------------------------------------- self test
def _hd_synth(f1, sr, N, B, parts=1, rolloff=1.0, fund=None, decay=0.0, noise=0.0, seed=5):
    """Stiff-string tone whose FIRST PARTIAL (what a tuner reads) is f1."""
    t = np.arange(N) / sr
    x = np.zeros(N)
    f0 = f1 / math.sqrt(1 + B)
    s = seed
    for n in range(1, parts + 1):
        fn = n * f0 * math.sqrt(1 + B * n * n)
        if fn > sr / 2 * 0.95:
            break
        amp = 1 / n ** rolloff
        if n == 1 and fund is not None:
            amp *= fund
        x += amp * np.sin(2 * np.pi * fn * t + n * 0.7)
    x *= np.exp(-decay * t)
    if noise:
        rnd = np.empty(N)
        for i in range(N):
            s = (s * 1103515245 + 12345) & 0x7fffffff
            rnd[i] = s / 0x7fffffff * 2 - 1
        x += noise * rnd
    return x * 0.2


def selftest():
    failures = 0
    N = HD_SAMPLES
    print("=== Full 88-key accuracy, 0.1-cent HD detector (44.1 + 48 kHz) ===")
    stats = {}
    for sr in (44100, 48000):
        for midi in range(MIDI_MIN, MIDI_MAX + 1):
            f = et_freq(midi) * 2 ** (7 / 1200)
            B = typical_b(midi)
            variants = [("sine", 0, {}), ("harmonics", 0, dict(parts=8)),
                        ("piano inharm+decay", B, dict(parts=12, decay=1.0)),
                        ("weak fund + noise", 0, dict(parts=8, fund=0.15, noise=0.05))]
            for name, BB, kw in variants:
                r = detect_pitch_hd(_hd_synth(f, sr, N, BB, **kw), sr)
                err = cents_between(r["freq"], f) if r else float("nan")
                s = stats.setdefault(name, [0.0, 0, 0, 0])
                s[3] += 1
                bad = r is None or abs(err) > 1.0
                if bad:
                    s[2] += 1
                    failures += 1
                    print(f"  FAIL {sr} {note_name(midi)} {name}: {err:+.2f} c")
                if r:
                    s[0] = max(s[0], abs(err))
                    s[1] += abs(err) <= 0.1
    for name, s in stats.items():
        print(f"  {name:<20} worst {s[0]:.3f} c | within 0.1 c: {s[1]}/{s[3]} | outside +/-1 c: {s[2]}")

    print("\n=== Weak / missing fundamental bass A0..C2 (multi-partial tracking) ===")
    bw, bbad, bn = 0.0, 0, 0
    for sr in (44100, 48000):
        for midi in range(21, 37):
            f = et_freq(midi) * 2 ** (-4 / 1200)
            for name, kw in [("fund=0", dict(parts=6, fund=0, rolloff=0.7, decay=0.8)),
                             ("fund=0 p2..p6", dict(parts=6, fund=0, rolloff=0.5, decay=1.2)),
                             ("fund=0.05+noise", dict(parts=8, fund=0.05, rolloff=0.7, decay=0.8, noise=0.02)),
                             ("fund=0.15", dict(parts=8, fund=0.15, rolloff=0.7, decay=0.8))]:
                r = detect_pitch_hd(_hd_synth(f, sr, N, typical_b(midi), **kw), sr)
                err = cents_between(r["freq"], f) if r else float("nan")
                bn += 1
                if r is None or abs(err) > 1.0:
                    bbad += 1
                    failures += 1
                    print(f"  FAIL {sr} {note_name(midi)} {name}: {err}")
                elif r:
                    bw = max(bw, abs(err))
    print(f"  {bn} cases, worst {bw:.3f} c, failures (>1 c): {bbad}")

    print("\n=== Inharmonicity recovery & custom stretch ===")
    sr = 48000
    samples = []
    for m in CAL_KEYS:
        B = typical_b(m) * 1.25          # a piano that differs from the typical curve
        f = et_freq(m)
        a = analyse_calibration_note(_hd_synth(f, sr, N, B, parts=12, rolloff=0.8, decay=0.6, noise=0.01), sr, f * 1.003)
        if not a or abs(a["B"] / B - 1) > 0.03:
            failures += 1
            print(f"  FAIL {note_name(m)}")
        samples.append({"midi": m, "B": a["B"] if a else float("nan")})
        print(f"  {note_name(m):<4} B true {B:.3e}  measured {a['B'] if a else float('nan'):.3e}"
              f"  err {((a['B'] / B - 1) * 100 if a else float('nan')):+.2f}%  partials used {a['used'] if a else 0}")
    curve = build_b_curve(samples)
    worst_b = max(abs(curve[m] / (typical_b(m) * 1.25) - 1) for m in range(21, 97))
    print(f"  B(k) curve worst relative error A0..C7: {worst_b * 100:.1f}%")
    st = build_custom_stretch(curve, 440.0)
    truth = [0.0] * 21 + [typical_b(m) * 1.25 for m in range(21, 109)]
    st_true = build_custom_stretch(truth, 440.0)
    worst_c = max(abs(st[m] - st_true[m]) for m in range(21, 109))
    print("  custom stretch (cents): " + "  ".join(f"{note_name(m)}:{st[m]:+.1f}" for m in range(21, 109, 6)))
    print(f"  custom stretch vs stretch from true B: worst diff {worst_c:.3f} c")
    if worst_c >= 1.0:
        failures += 1
    worst_oct = 0.0
    for L in range(21, 97):
        U = L + 12
        a_, b_ = (6, 3) if U <= 52 else ((4, 2) if U <= 77 else (2, 1))
        fL = et_freq(L) * 2 ** (st[L] / 1200)
        fU = et_freq(U) * 2 ** (st[U] / 1200)
        worst_oct = max(worst_oct, abs(1200 * math.log2(partial_freq(fL, curve[L], a_) / partial_freq(fU, curve[U], b_))))
    print(f"  octave partial coincidence worst mismatch: {worst_oct:.4f} c")
    if worst_oct >= 0.5:
        failures += 1
    # profile round trip (browser-compatible JSON)
    import tempfile
    p = validate_profile(json.loads(json.dumps({"version": 1, "name": "My Piano", "samples": samples})))
    ok = p is not None and len(p["samples"]) == len(CAL_KEYS)
    print(f"  profile JSON round trip: {'ok' if ok else 'FAIL'}")
    failures += not ok
    print("\nRailsback curve:", "  ".join(f"{note_name(m)}:{railsback_cents(m):+.1f}" for m in range(21, 109, 6)))
    print("RESULT:", "PASS" if failures == 0 else f"{failures} FAILURES")
    return 0 if failures == 0 else 1


def main():
    ap = argparse.ArgumentParser(description="Real-time High-Definition 88-key acoustic piano tuner")
    ap.add_argument("--a4", type=float, default=440.0, help="reference pitch for A4 (430-450)")
    ap.add_argument("--et", action="store_true", help="use equal temperament instead of Railsback stretch")
    ap.add_argument("--custom", action="store_true", help="use the Custom (My Piano) curve from the calibration profile")
    ap.add_argument("--calibrate", action="store_true", help="interactive 'Calibrate My Piano' (measure inharmonicity, build custom stretch)")
    ap.add_argument("--profile", metavar="FILE", default=None, help=f"calibration profile JSON (default {PROFILE_FILE}); browser exports work too")
    ap.add_argument("--lock", metavar="NOTE", help="start locked to a key, e.g. A4 or key number 49")
    ap.add_argument("--gate", type=float, default=-55.0, help="noise gate in dBFS (default -55)")
    ap.add_argument("--device", type=int, default=None, help="input device index")
    ap.add_argument("--samplerate", type=int, default=None, help="sample rate (default: device default)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="test pitch accuracy, bass multi-partial tracking and calibration")
    args = ap.parse_args()
    if not 430 <= args.a4 <= 450:
        ap.error("--a4 must be between 430 and 450")
    if args.selftest:
        return selftest()
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0
    if args.calibrate:
        return run_calibration(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
