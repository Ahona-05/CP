# Real-Time Speaker Identification and Pitch Analysis

Speak into the microphone and the program tells **who is speaking** (or
"Unknown"), the **emotion** (angry, happy, neutral or sad), the **pitch** of the
voice, and an estimated **gender**.

## Start (Windows)

1. Copy everything in this folder into your old project folder
   (the one that contains `.venv`, `data` and `pretrained_models`).
2. Double-click `1_SETUP.bat` once. Wait for "DONE".
3. Double-click `2_START_APP.bat`.

A new computer needs Python 3.12. The first start needs internet to download the
emotion model (378 MB) and, if it is missing, the voice model (83 MB).

The app opens in its own Edge or Chrome window. It runs only on this computer.

## The pages

| Page | What it does |
|---|---|
| Live | Live answer while people talk, or from a sound file |
| People | Record or import voices of registered people, and of strangers for testing |
| Pitch | Pitch line of a recording; add noise and compare ACF with our hybrid |
| Results | Tests the system, chooses the threshold, finds weak recordings |
| History | Every answer, stored in SQLite; can be saved for Excel |
| ESP32 | Wiring picture and connection check |

**Refresh** (top right) empties the screen for the next person. Recordings, results
and history stay saved.

Voices saved as "Stranger" go to `data/unknown_speakers/`. The app never learns
them; the Results page uses them to test "Unknown".

## ESP32 microphone

The ESP32 sends the sound of an INMP441 microphone through the USB cable; the
laptop does the recognition. The light on the board turns on for a registered person.

| INMP441 | VDD | GND | L/R | SD | WS | SCK |
|---|---|---|---|---|---|---|
| ESP32-S3 | 3V3 | GND | GND | GPIO 6 | GPIO 5 | GPIO 4 |
| older ESP32 | 3V3 | GND | GND | GPIO 33 | GPIO 25 | GPIO 26 |

1. Arduino IDE > File > Preferences > Additional boards manager URLs:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. Boards Manager: install **esp32** by Espressif Systems (tested: compiles with 3.3.13 and 4.0.0).
3. Open `esp32_microphone/esp32_microphone.ino`, choose the board **ESP32S3 Dev Module** (older ESP32: **ESP32 Dev Module**) and the port.
   *USB CDC On Boot* is Enabled for the socket "USB" and Disabled for "COM"/"UART". Press Upload.
4. In the app open the ESP32 page and press **Check the ESP32**.

## How it works

```
microphone -> speech detection (STE + ZCR) -> pitch: APS + CAMDF
                                               -> reliability -> adaptive fusion
                                               -> confidence peak selection -> F0 -> gender
                       |
                       +-> speech only -> ECAPA-TDNN voiceprint -> compare with
                       |   registered people -> name / not sure / Unknown
                       |
                       +-> speech only -> WavLM description -> minus normal speech
                           of the registered people -> classifier -> emotion
```

| File | Content |
|---|---|
| `app.py` | the program behind the window |
| `ui/` | the pages (HTML, CSS, JavaScript) |
| `esp32_microphone/` | the program for the ESP32 |
| `voice/esp32.py` | receives and checks the sound of the ESP32 |
| `voice/spectrum.py` | the live picture of the sound |
| `voice/preprocess.py` | speech detection, adaptive Wiener filter |
| `voice/pitch.py` | ACF, AMDF, CAMDF, APS and the hybrid method |
| `voice/encoder.py` | the ECAPA-TDNN voice model |
| `voice/speakers.py` | registered people and the decision |
| `voice/emotion.py` | WavLM and the emotion classifier |
| `voice/analysis.py` | the whole pipeline and live listening |
| `voice/evaluate.py` | accuracy test and confusion matrix |
| `tools/pitch_benchmark.py` | pitch comparison with known true pitch |
| `tools/outside_benchmark.py` | speaker test with an outside dataset |
| `tools/train_emotion.py` | trains and tests the emotion classifier |
| `tools/emotion_datasets.py` | the six emotion datasets and their links |

## Pitch results

![Pitch comparison](results/pitch_comparison.png)

Full table: [`results/pitch_results.txt`](results/pitch_results.txt). The outside
voices come from [AudioMNIST](https://github.com/soerenab/AudioMNIST).

## Emotion results

![Emotion results](results/emotion_confusion.png)

Full table: [`results/emotion_results.txt`](results/emotion_results.txt). Every
tested person was new to the classifier.

## Known limits


- Gender is estimated from pitch only (boundary 165 Hz): a low female or high
  male voice can be wrong.
- Emotion was learnt from acted speech. Real feelings are weaker, so expect more
  mistakes in normal use. The registered recordings must be in a calm voice.
- Fake voice detection is not built yet.
- Our APS follows the published idea (accumulated power spectrum of sub-frames);
  the exact formula should be confirmed with the authors of the paper.

## Privacy

`data/` is never uploaded: this repository is public and voices are personal.

## Tests

`python -m pytest`
