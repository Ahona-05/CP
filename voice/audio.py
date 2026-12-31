"""Loading, recording and checking audio."""
import queue
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import SAMPLE_RATE

AUDIO_TYPES = {".wav", ".flac", ".ogg", ".opus", ".mp3"}


def to_standard(audio, sample_rate):
    """Any audio array -> mono, 16 kHz, no DC/rumble, float32."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != SAMPLE_RATE:
        common = gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // common, int(sample_rate) // common)
    if len(audio) > 100:
        audio = sosfiltfilt(butter(2, 50, "highpass", fs=SAMPLE_RATE, output="sos"), audio)
    return audio.astype(np.float32)


def normalize(audio, peak=0.9):
    top = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return audio if top < 1e-6 else (audio * (peak / top)).astype(np.float32)


def load(source, name=None):
    """source: a path, or an open file together with its name."""
    name = name or Path(source).name
    try:
        audio, sample_rate = sf.read(source if hasattr(source, "read") else str(source),
                                     dtype="float32", always_2d=True)
    except Exception as exc:
        raise ValueError(f"Could not read this audio file: {name}") from exc
    if audio.size == 0:
        raise ValueError(f"This audio file is empty: {name}")
    return to_standard(audio, sample_rate)


def write(file, audio):
    sf.write(file, np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16", format="WAV")


def save(path, audio):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(str(path), audio)


def add_noise(audio, noise, snr_db):
    """Mix noise into audio at the requested signal-to-noise ratio."""
    noise = np.resize(noise, len(audio))
    gain = np.sqrt(np.mean(audio**2) / (np.mean(noise**2) * 10 ** (snr_db / 10) + 1e-12))
    return (audio + gain * noise).astype(np.float32)


class Microphone:
    """Collects sound from the default microphone in the background."""

    def __init__(self):
        self.blocks = queue.SimpleQueue()
        self.stream = None

    def start(self):
        import sounddevice as sd
        self.blocks = queue.SimpleQueue()
        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                callback=lambda block, *_: self.blocks.put(block[:, 0].copy()))
            self.stream.start()
        except Exception as exc:
            self.stream = None
            raise RuntimeError(
                "The microphone could not be opened. Check that it is connected and that "
                "Windows Settings > Privacy > Microphone allows desktop apps.") from exc

    def take(self):
        """Everything heard since the last call."""
        blocks = []
        while not self.blocks.empty():
            blocks.append(self.blocks.get())
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
