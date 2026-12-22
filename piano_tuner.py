#!/usr/bin/env python3
"""
piano_tuner.py - real-time tuner for an 88-key acoustic piano (A0 27.50 Hz .. C8 4186.01 Hz)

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

Keys while running:
  Left / Right (or , / .)  step the locked key down / up one semitone
  [ / ]                    step one octave
  l                        toggle lock <-> auto-detect (locks onto the current note)
  s                        toggle Railsback stretch <-> equal temperament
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
    f = et_freq(midi, a4)
    return f * 2.0 ** (railsback_cents(midi) / 1200.0) if curve == "stretch" else f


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


def fmt_cents(c):
    return f"{c:+.1f} c"


def run(args):
    try:
        import sounddevice as sd
    except Exception as e:  # PortAudio missing etc.
        print("Could not load sounddevice/PortAudio:", e)
        print("Install with:  pip install numpy sounddevice   (Linux also: sudo apt install libportaudio2)")
        return 1

    state = {
        "a4": args.a4,
        "curve": "et" if args.et else "stretch",
        "mode": "lock" if args.lock else "auto",
        "lock": parse_note(args.lock) if args.lock else 69,
        "gate_db": args.gate,
        "tuned": load_progress(),
    }
    ring = np.zeros(ANALYSIS_LEN)
    ring_lock = threading.Lock()
    sr_holder = {}

    def audio_cb(indata, frames, time_info, status):
        nonlocal ring
        x = indata[:, 0]
        with ring_lock:
            if frames >= ANALYSIS_LEN:
                ring = x[-ANALYSIS_LEN:].copy()
            else:
                ring = np.concatenate([ring[frames:], x])

    try:
        stream = sd.InputStream(channels=1, samplerate=args.samplerate, blocksize=1024,
                                device=args.device, callback=audio_cb)
        stream.start()
    except Exception as e:
        print("Could not open the microphone:", e)
        print("Try --list-devices and then --device N.")
        return 1
    sr = stream.samplerate
    tone = Tone(sd)

    hist, smooth, last_good = [], None, 0.0
    last_midi = None
    use_color = sys.stdout.isatty() and os.name != "nt" or os.environ.get("WT_SESSION")

    def color(txt, code):
        return f"\x1b[{code}m{txt}\x1b[0m" if use_color else txt

    print("\x1b[2J", end="")
    try:
        with KeyReader() as keys:
            while True:
                key = keys.get()
                cur = state["lock"] if state["mode"] == "lock" else (last_midi if last_midi is not None else state["lock"])
                if key in ("q", "Q", "\x03"):
                    break
                elif key in ("LEFT", ","):
                    state["lock"], state["mode"] = max(MIDI_MIN, cur - 1), "lock"; smooth, hist = None, []
                elif key in ("RIGHT", "."):
                    state["lock"], state["mode"] = min(MIDI_MAX, cur + 1), "lock"; smooth, hist = None, []
                elif key == "[":
                    state["lock"], state["mode"] = max(MIDI_MIN, cur - 12), "lock"; smooth, hist = None, []
                elif key == "]":
                    state["lock"], state["mode"] = min(MIDI_MAX, cur + 12), "lock"; smooth, hist = None, []
                elif key in ("l", "L"):
                    if state["mode"] == "lock":
                        state["mode"] = "auto"
                    else:
                        state["lock"], state["mode"] = cur, "lock"
                    smooth, hist = None, []
                elif key in ("s", "S"):
                    state["curve"] = "et" if state["curve"] == "stretch" else "stretch"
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
                if tone.stream is not None:
                    m = state["lock"] if state["mode"] == "lock" else (last_midi or 69)
                    tone.freq = target_freq(m, state["a4"], state["curve"])

                with ring_lock:
                    buf = ring.copy()
                level_db = 20 * math.log10(rms(buf[-2048:]) + 1e-12)
                result = None
                if level_db > state["gate_db"]:
                    if state["mode"] == "lock":
                        tf = target_freq(state["lock"], state["a4"], state["curve"])
                        result = detect_pitch(buf, sr, (tf * 2 ** (-5.5 / 12), tf * 2 ** (5.5 / 12)))
                        if result and abs(cents_between(result["freq"], tf)) > 560:
                            result = None
                    else:
                        result = detect_pitch(buf, sr, None)
                    if result and result["clarity"] < 0.5:
                        result = None
                now = time.time()
                if result:
                    hist.append(result["freq"])
                    hist = hist[-5:]
                    med = float(np.median(hist))
                    if smooth is None or abs(cents_between(med, smooth)) > 60:
                        smooth = med
                    else:
                        smooth = 0.7 * smooth + 0.3 * med
                    last_good = now
                elif now - last_good > 0.7:
                    smooth, hist = None, []

                lines = []
                curve_name = "Railsback stretch" if state["curve"] == "stretch" else "Equal temperament"
                mode_name = f"LOCKED to {note_name(state['lock'])}" if state["mode"] == "lock" else "AUTO-detect"
                lines.append(f" Piano Tuner   A4={state['a4']:.1f} Hz   {curve_name}   {mode_name}   "
                             f"tuned {len(state['tuned'])}/88   input {level_db:5.1f} dB")
                lines.append("-" * 78)
                if smooth is not None:
                    midi = state["lock"] if state["mode"] == "lock" else nearest_midi(smooth, state["a4"], state["curve"])
                    last_midi = midi
                    tgt = target_freq(midi, state["a4"], state["curve"])
                    c = cents_between(smooth, tgt)
                    mark = " [tuned]" if midi in state["tuned"] else ""
                    lines.append(f"   Note: {note_name(midi):<4} (key #{key_number(midi)}){mark}")
                    lines.append(f"   Detected: {smooth:8.2f} Hz    Target: {tgt:8.2f} Hz    "
                                 f"Stretch: {fmt_cents(railsback_cents(midi)) if state['curve'] == 'stretch' else '+0.0 c'}")
                    cs = color(f"{c:+.1f} cents", "32" if abs(c) <= 2 else "33" if abs(c) <= 10 else "31")
                    status = "IN TUNE" if abs(c) <= 2 else ("SHARP - tune down" if c > 0 else "FLAT - tune up")
                    lines.append(f"   Offset: {cs}    {status}")
                    lines.append("   " + meter_line(c))
                else:
                    if state["mode"] == "lock":
                        m = state["lock"]
                        lines.append(f"   Note: {note_name(m):<4} (key #{key_number(m)})   Target: "
                                     f"{target_freq(m, state['a4'], state['curve']):.2f} Hz")
                    else:
                        lines.append("   Note: --")
                    lines.append("   Listening... play a note" if level_db > state["gate_db"] else "   (quiet)")
                    lines.append("")
                    lines.append("   " + meter_line(None))
                lines.append("-" * 78)
                lines.append(" <-/-> step key   [ ] octave   l lock/auto   s stretch/ET   m mark tuned")
                lines.append(" t reference tone   +/- A4   q quit" + ("   (tone ON)" if tone.stream else ""))
                sys.stdout.write("\x1b[H" + "\n".join(l.ljust(90) for l in lines) + "\n")
                sys.stdout.flush()
                time.sleep(0.06)
    except KeyboardInterrupt:
        pass
    finally:
        tone.stop()
        stream.stop()
        stream.close()
        print()
    return 0


# ----------------------------------------------------------------- self test
def synth(f, sr, n, partials=1, B=0.0, decay=0.0, weak_fund=False, noise=0.0, seed=12345):
    t = np.arange(n) / sr
    v = np.zeros(n)
    for k in range(1, partials + 1):
        fk = k * f * math.sqrt(1 + B * k * k)
        if fk > sr / 2 * 0.95:
            break
        amp = 0.15 if (k == 1 and weak_fund) else 1.0 / k
        v += amp * np.sin(2 * np.pi * fk * t + k * 0.7)
    v *= np.exp(-decay * t)
    if noise:
        rng = np.random.RandomState(seed)
        v += noise * rng.uniform(-1, 1, n)
    return v * 0.2


def selftest():
    check = [21, 36, 60, 69, 96, 108]
    worst_all = 0.0
    failures = 0
    total = 0
    for sr in (44100, 48000):
        for midi in range(MIDI_MIN, MIDI_MAX + 1):
            f = et_freq(midi) * 2 ** (7 / 1200)
            B = 0.0004 if midi < 40 else 0.00008 * 2 ** ((midi - 40) / 14)
            variants = [("sine", dict()), ("harmonics", dict(partials=8)),
                        ("piano inharm+decay", dict(partials=12, B=B, decay=1.0)),
                        ("weak fund + noise", dict(partials=8, weak_fund=True, noise=0.05))]
            for name, kw in variants:
                x = synth(f, sr, ANALYSIS_LEN, **kw)
                r = detect_pitch(x, sr)
                total += 1
                err = cents_between(r["freq"], f) if r else float("nan")
                bad = r is None or abs(err) > 2.0
                failures += bad
                if r:
                    worst_all = max(worst_all, abs(err))
                if midi in check or bad:
                    print(f"{sr} {note_name(midi):<4} {name:<20} f1={f:9.3f}  det="
                          f"{(r['freq'] if r else float('nan')):9.3f}  err={err:+6.2f} c{'  <-- FAIL' if bad else ''}")
    print(f"\n{total} cases, {failures} outside +/-2 cents, worst |err| = {worst_all:.2f} cents")
    print("Railsback curve:", "  ".join(f"{note_name(m)}:{railsback_cents(m):+.1f}" for m in range(21, 109, 6)))
    return 0 if failures == 0 else 1


def main():
    ap = argparse.ArgumentParser(description="Real-time 88-key acoustic piano tuner")
    ap.add_argument("--a4", type=float, default=440.0, help="reference pitch for A4 (430-450)")
    ap.add_argument("--et", action="store_true", help="use equal temperament instead of Railsback stretch")
    ap.add_argument("--lock", metavar="NOTE", help="start locked to a key, e.g. A4 or key number 49")
    ap.add_argument("--gate", type=float, default=-55.0, help="noise gate in dBFS (default -55)")
    ap.add_argument("--device", type=int, default=None, help="input device index")
    ap.add_argument("--samplerate", type=int, default=None, help="sample rate (default: device default)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="test pitch detection on synthetic tones")
    args = ap.parse_args()
    if not 430 <= args.a4 <= 450:
        ap.error("--a4 must be between 430 and 450")
    if args.selftest:
        return selftest()
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
