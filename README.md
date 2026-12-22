# Piano Tuner HD

A High-Definition 88-key tuner for acoustic pianos (A0 27.50 Hz to C8 4186.01 Hz), with a 0.1-cent readout and a stretch curve you can calibrate to your own piano.

**Use it on iPhone, iPad or any computer:** **https://fordcrews.github.io/piano-tuner/**

On iPhone, open that link in Safari, tap **Start microphone** and allow microphone access.
To keep it like an app, tap **Share**, then **Add to Home Screen**. It then opens full-screen as "Piano Tuner".

For the best accuracy on a computer, use a wired USB microphone placed near the soundboard. Avoid Bluetooth microphones: in mic mode they usually drop to a narrow, compressed audio band.

## High-Def upgrades

- **Calibrate My Piano (9-key inharmonicity calibration).** Strike A0, F1, C2, A2, E3, C4, A4, F5 and C6 one at a time and let each ring for about 1.5 s. The tuner measures partials 1–8 of each sample key, fits each string's inharmonicity (B), and interpolates a B curve across the keyboard. Any sample key can be re-struck or skipped.
- **Custom stretch curve.** From the measured inharmonicity the tuner builds a "Custom (My Piano)" stretch curve that lines up octave partials, so the targets follow your piano instead of an average one. The curve menu offers Custom, Railsback stretch and Equal temperament.
- **0.1-cent readout and strobe bar.** Cents are shown to one decimal place, and a fine ±5 ¢ strobe bar scrolls flat or sharp and stands still when the note is at 0.0 ¢.
- **Multi-partial bass tracking.** Low strings (A0–C2) whose fundamental is weak or missing are read from their upper partials, so the bass still locks on.
- **Microphone selector (browser).** Pick which input to use, for example a USB microphone on a computer.
- **JSON profile export/import.** Save the calibration as a JSON profile and load it again later or on another device. The browser keeps the profile in local storage; profiles are interchangeable between the browser and Python versions.
- **Python calibration.** `--calibrate` runs the interactive "Calibrate My Piano" flow, `--custom` starts on the Custom curve, and `--profile FILE` chooses the profile JSON (browser exports work too).

## Browser version (index.html)

- Works offline once loaded. It is a single self-contained page and uses the microphone through the Web Audio API.
- High-Definition pitch detection: YIN plus fundamental refinement, with the spectral peak of the partials measured precisely, so the stretched upper partials of piano strings don't pull the reading sharp. Long analysis windows reach down to A0.
- Auto-detect mode, or Lock to key: tap a key on the 88-key keyboard, or use the Left/Right arrow keys (Shift for an octave).
- Curves: Railsback stretch (about -18 cents at A0, near 0 in the middle, about +25 cents at C8), equal temperament, or Custom after calibration. A4 is adjustable from 430 to 450 Hz.
- Large note and cents readout (0.1 ¢), a needle meter (green within 2 cents, amber within 10, red beyond), the fine strobe bar, a pitch-stability trace, a reference-tone button, and a tuned-key checklist that is saved on the device.
- Tuned for iPhone Safari and Add to Home Screen: audio starts on the tap, safe-area padding, and no double-tap zoom on buttons.
- Microphone access requires HTTPS, which the GitHub Pages link provides.

## Python terminal version (piano_tuner.py)

Same High-Def detection, bass multi-partial tracking, calibration and custom stretch curve, with a terminal cents meter.

    pip install numpy sounddevice        # Linux also: sudo apt install libportaudio2
    python piano_tuner.py                # add --et, --custom, --a4 442, --lock A4, --list-devices
    python piano_tuner.py --calibrate    # interactive 'Calibrate My Piano'; saves the profile
    python piano_tuner.py --custom --profile my-piano.json
    python piano_tuner.py --selftest     # check pitch accuracy, bass tracking and calibration on synthetic tones

The default profile file is `~/.piano_tuner_profile.json`.

Keys: Left/Right (or , / .) step the locked key, [ / ] octave, l lock/auto, s cycle curve (Railsback stretch / equal temperament / custom), c calibrate, m mark tuned, t reference tone, +/- A4, q quit.

## Accuracy

Tested on synthetic tones at 44.1 and 48 kHz across all 88 keys. On pure sines, harmonic tones and piano-like tones with stretched partials and decay, both versions stay within 0.1 cent (worst 0.035 cent). On tones with a weak fundamental plus noise, the worst error is under 1 cent (0.93 cent in the browser, 0.65 cent in Python). Bass notes from A0 to C2 with a weak or missing fundamental are read within 0.005 cent. Recovered inharmonicity is within 0.05% on the sample keys, and the custom stretch curve is within 0.55 cent of the curve computed from the true values.

These figures come from synthetic tones; the tuner has not yet been checked against a real piano and microphone.
