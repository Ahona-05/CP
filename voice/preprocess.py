"""Voice activity detection (STE + ZCR) and adaptive Wiener noise reduction."""
import numpy as np
from scipy.signal import istft, stft

from .config import HOP, SAMPLE_RATE, VAD_FRAME


def frame(audio, length, hop=HOP):
    """Overlapping frames; frame i is centred on sample i * hop."""
    padded = np.pad(audio, (length // 2, length // 2))
    return np.lib.stride_tricks.sliding_window_view(padded, length)[::hop]


def energy_and_zcr(audio):
    frames = frame(audio, VAD_FRAME)
    ste = np.mean(frames**2, axis=1)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    return ste, zcr


def detect_speech(audio):
    """True for every 10 ms frame that contains speech."""
    ste, zcr = energy_and_zcr(audio)
    db = 10 * np.log10(ste + 1e-12)
    alive = db[db > -100]          # ignore the exact silence some microphones start with
    if len(alive) < 5:
        return np.zeros(len(ste), dtype=bool)
    floor, peak = np.percentile(alive, 10), np.percentile(alive, 95)
    if peak < -65 or peak - floor < 6:   # a very quiet room, or only steady noise
        return np.zeros(len(ste), dtype=bool)
    threshold = max(peak - 30, floor + min(6, 0.5 * (peak - floor)))
    voiced = (db > threshold) & (zcr < 0.35)
    # Weak consonants (s, sh, f) have low energy but many zero crossings.
    near = np.convolve(voiced, np.ones(15), "same") > 0
    mask = voiced | (near & (db > threshold - 6))
    # Close gaps shorter than 100 ms, then drop bursts shorter than 60 ms (clicks).
    mask = _remove_runs(mask, False, 10)
    return _remove_runs(mask, True, 6)


def _remove_runs(mask, value, shorter_than):
    mask = mask.copy()
    edges = np.flatnonzero(np.diff(np.r_[-1, mask.astype(int), -1]))
    for start, end in zip(edges[:-1], edges[1:]):
        inside = start > 0 and end < len(mask)
        if mask[start] == value and end - start < shorter_than and (inside or value):
            mask[start:end] = not value
    return mask


def keep_speech(audio, mask):
    """Cut out the silent parts."""
    return audio[np.repeat(mask, HOP)[:len(audio)]]


def estimate_snr(audio, mask):
    """Rough loudness of speech over background, in dB."""
    ste, _ = energy_and_zcr(audio)
    rest = ste[~mask & (ste > 1e-10)]
    if not mask.any() or len(rest) < 5:
        return 60.0
    noise = float(np.median(rest))
    return float(10 * np.log10(max(np.mean(ste[mask]) - noise, 1e-12) / noise))


def wiener(audio, mask=None):
    """Adaptive Wiener filter working on the spectrum.

    The noise spectrum is learnt from the non-speech frames; the gain in every
    frequency bin follows the decision-directed signal-to-noise estimate.
    """
    if len(audio) < 1024:
        return audio.copy()
    size, hop = 512, 128
    _, times, spectrum = stft(audio, SAMPLE_RATE, nperseg=size, noverlap=size - hop)
    power = np.abs(spectrum) ** 2
    if mask is None:
        mask = detect_speech(audio)
    index = np.minimum((times * SAMPLE_RATE / HOP).astype(int), len(mask) - 1)
    quiet = ~mask[index] & (power.sum(axis=0) > 1e-12)
    if quiet.sum() >= 8:
        noise = power[:, quiet].mean(axis=1)
    else:
        noise = np.percentile(power, 10, axis=1)
    noise = np.maximum(noise, 1e-14)

    posterior = power / noise[:, None]
    gain = np.empty_like(power)
    previous = np.ones(len(noise))
    for t in range(power.shape[1]):
        prior = 0.98 * previous + 0.02 * np.maximum(posterior[:, t] - 1, 0)
        g = np.maximum(prior / (1 + prior), 0.1)
        gain[:, t] = g
        previous = g**2 * posterior[:, t]
    _, clean = istft(spectrum * gain, SAMPLE_RATE, nperseg=size, noverlap=size - hop)
    clean = clean[:len(audio)]
    return np.pad(clean, (0, len(audio) - len(clean))).astype(np.float32)
