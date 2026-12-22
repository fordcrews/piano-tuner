# Piano Tuner

An 88-key tuner for acoustic pianos (A0 27.50 Hz to C8 4186.01 Hz).

**Use it on iPhone, iPad or any computer:** **https://fordcrews.github.io/piano-tuner/**

On iPhone, open that link in Safari, tap **Start microphone** and allow microphone access.
To keep it like an app, tap **Share**, then **Add to Home Screen**. It then opens full-screen as "Piano Tuner".

## Browser version (index.html)

- Works offline once loaded. It is a single self-contained page and uses the microphone through the Web Audio API.
- Real-time pitch detection: YIN with parabolic interpolation, then the fundamental is isolated and its spectral peak measured, so the stretched upper partials of piano strings don't pull the reading sharp. Long analysis windows (16,384 samples) reach down to A0.
- Auto-detect mode, or Lock to key: tap a key on the 88-key keyboard, or use the Left/Right arrow keys (Shift for an octave).
- Railsback stretch tuning (about -18 cents at A0, near 0 in the middle, about +25 cents at C8) or equal temperament, with A4 adjustable from 430 to 450 Hz.
- Large note and cents readout, a needle meter (green within 2 cents, amber within 10, red beyond), a pitch-stability trace, a reference-tone button, and a tuned-key checklist that is saved on the device.
- Tuned for iPhone Safari and Add to Home Screen: audio starts on the tap, safe-area padding, and no double-tap zoom on buttons.
- Microphone access requires HTTPS, which the GitHub Pages link provides.

## Python terminal version (piano_tuner.py)

Same detection, 88-key range, stretch curve and key-lock mode, with a terminal cents meter.

    pip install numpy sounddevice        # Linux also: sudo apt install libportaudio2
    python piano_tuner.py                # add --et, --a4 442, --lock A4, --list-devices
    python piano_tuner.py --selftest     # check the pitch detection on synthetic tones

Keys: Left/Right (or , / .) step the locked key, [ / ] octave, l lock/auto, s stretch/equal temperament, m mark tuned, t reference tone, +/- A4, q quit.

## Accuracy

On synthetic tones across all 88 keys (pure sine, harmonics, piano-like tones with stretched partials, weak fundamental with noise), both versions read within about 2 cents. The worst case was 2.0 cents on a piano-like C8.
