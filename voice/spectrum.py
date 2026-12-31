"""Picture of the sound: which frequencies are present at which moment."""
import numpy as np

from .config import SAMPLE_RATE

STEP = 320            # one column every 20 ms
WINDOW = 1024
ROWS = 96
LOW, HIGH = 60.0, 6000.0
NFFT = 4096
_CENTRES = np.geomspace(LOW, HIGH, ROWS)
_POSITION = _CENTRES * NFFT / SAMPLE_RATE
_SHAPE = np.hanning(WINDOW)


def _levels(frames):
    """Loudness in dB per frame and row (row 0 = lowest frequency)."""
    power = np.abs(np.fft.rfft(frames * _SHAPE, NFFT)) ** 2 / (WINDOW / 4) ** 2
    left = _POSITION.astype(int)
    part = _POSITION - left
    return 10 * np.log10(power[:, left] * (1 - part) + power[:, left + 1] * part + 1e-12)


def _to_bytes(levels, top):
    return (np.clip((levels - top + 55) / 55, 0, 1) * 255).astype(np.uint8)


def picture(audio):
    """All columns of a recording: uint8 array [time, frequency]."""
    padded = np.pad(audio, (WINDOW // 2, WINDOW))
    count = max(1, len(audio) // STEP)
    frames = np.stack([padded[i * STEP:i * STEP + WINDOW] for i in range(count)])
    levels = _levels(frames)
    return _to_bytes(levels, max(levels.max(), -50))


class LivePicture:
    """The same, column by column, while the sound arrives."""

    def __init__(self):
        self.rest = np.zeros(WINDOW // 2, np.float32)
        self.top = -45.0

    def add(self, sound):
        self.rest = np.concatenate([self.rest, sound])
        count = (len(self.rest) - WINDOW) // STEP + 1
        if count < 1:
            return np.zeros((0, ROWS), np.uint8)
        levels = _levels(np.stack([self.rest[i * STEP:i * STEP + WINDOW] for i in range(count)]))
        self.rest = self.rest[count * STEP:]
        self.top = max(levels.max(), self.top - 0.05 * count, -45.0)     # follow the loudness slowly
        return _to_bytes(levels, self.top)
