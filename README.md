# Real-Time Speaker Identification and Pitch Analysis

Speak into the microphone and the program tells **who is speaking** (or
"Unknown"), the **pitch** of the voice, and an estimated **gender**.

## Start (Windows)

1. Copy everything in this folder into your old project folder
   (the one that contains `.venv`, `data` and `pretrained_models`).
2. Double-click `1_SETUP.bat` once. Wait for "DONE".
3. Double-click `2_START_APP.bat`.

A new computer needs Python 3.12 and, the first time only, internet to download
the voice model (about 83 MB).

## The five tabs

| Tab | What it does |
|---|---|
| Identify | Live answer while people talk, or from a sound file |
| Register | Record or import voices for a person |
| Pitch | Pitch line of a recording; add noise and compare ACF with our hybrid |
| Results | Tests the system, chooses the threshold, finds weak recordings |
| History | Every answer, stored in SQLite |

Put recordings of people who are **not** registered in `data/unknown_speakers/`
(any names); the Results tab uses them to test "Unknown".

## How it works

```
microphone -> speech detection (STE + ZCR) -> pitch: APS + CAMDF
                                               -> reliability -> adaptive fusion
                                               -> confidence peak selection -> F0 -> gender
                       |
                       +-> speech only -> ECAPA-TDNN voiceprint -> compare with
                           registered people -> name / not sure / Unknown
```

| File | Content |
|---|---|
| `app.py` | the window |
| `voice/preprocess.py` | speech detection, adaptive Wiener filter |
| `voice/pitch.py` | ACF, AMDF, CAMDF, APS and the hybrid method |
| `voice/encoder.py` | the ECAPA-TDNN voice model |
| `voice/speakers.py` | registered people and the decision |
| `voice/analysis.py` | the whole pipeline and live listening |
| `voice/evaluate.py` | accuracy test and confusion matrix |
| `tools/pitch_benchmark.py` | pitch comparison with known true pitch |

## Pitch results

![Pitch comparison](results/pitch_comparison.png)

Full table: [`results/pitch_results.txt`](results/pitch_results.txt). The outside
voices come from [AudioMNIST](https://github.com/soerenab/AudioMNIST).

## Known limits

- Gender is estimated from pitch only (boundary 165 Hz): a low female or high
  male voice can be wrong.
- Emotion, fake voice detection and the ESP32 are not built yet.
- Our APS follows the published idea (accumulated power spectrum of sub-frames);
  the exact formula should be confirmed with the authors of the paper.

## Privacy

`data/` is never uploaded: this repository is public and voices are personal.

## Tests

`python -m pytest`
