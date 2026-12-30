"""Fundamental frequency (F0): ACF, AMDF, CAMDF, APS and the proposed hybrid.

Every method turns a 50 ms frame into a curve over "lag" (candidate pitch
periods). The lag where the curve peaks is the pitch period.

Hybrid = APS curve + CAMDF curve
         -> Reliability Analysis   (how clear is each curve's peak in this frame?)
         -> Adaptive Fusion        (the clearer curve gets the larger weight)
         -> Confidence Peak Selection (best smooth path through the fused peaks)

APS   : N. Parvin et al., IJITCS 2024 - accumulated power spectrum of shorter
        sub-frames, turned into an autocorrelation function.
CAMDF : W. Zhang, G. Xu, Y. Wang, "Pitch estimation based on Circular AMDF",
        ICASSP 2002.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import F0_MAX, F0_MIN, PITCH_FRAME, SAMPLE_RATE
from .preprocess import frame

LAG_MIN = int(SAMPLE_RATE / F0_MAX)
LAG_MAX = int(np.ceil(SAMPLE_RATE / F0_MIN))
LAGS = np.arange(LAG_MIN, LAG_MAX + 1)
NFFT = 2048
SUB_FRAME = PITCH_FRAME * 3 // 5     # 30 ms
CAMDF_TRUST = 0.4                    # CAMDF is the weaker method in noise (tuned)
VOICING_THRESHOLD = 0.6


def pitch_frames(audio):
    """Band-limit to the pitch region, frame, remove the mean of each frame."""
    band = butter(4, [50, 900], "bandpass", fs=SAMPLE_RATE, output="sos")
    frames = frame(sosfiltfilt(band, audio), PITCH_FRAME)
    return frames - frames.mean(axis=1, keepdims=True)


def _from_power(power):
    curve = np.fft.irfft(power, axis=-1)
    return curve[:, LAGS] / (curve[:, :1] + 1e-12)


def acf(frames):
    """Autocorrelation function."""
    return _from_power(np.abs(np.fft.rfft(frames * np.hamming(PITCH_FRAME), NFFT)) ** 2)


def amdf(frames):
    """Average magnitude difference function, flipped so that peaks mean pitch."""
    d = np.stack([np.abs(frames[:, lag:] - frames[:, :-lag]).mean(axis=1) for lag in LAGS], 1)
    return 1 - d / (d.max(axis=1, keepdims=True) + 1e-12)


def camdf(frames):
    """Circular AMDF, flipped so that peaks mean pitch."""
    twice = np.concatenate([frames, frames], axis=1)
    n = PITCH_FRAME
    d = np.stack([np.abs(twice[:, lag:lag + n] - frames).mean(axis=1) for lag in LAGS], 1)
    return 1 - d / (d.max(axis=1, keepdims=True) + 1e-12)


def aps(frames):
    """Autocorrelation computed from the accumulated power spectrum.

    Each frame is split into three shorter sub-frames whose power spectra are
    added together: speech harmonics add up, random noise averages out. The
    spectrum of the background, learnt from the quietest frames, is subtracted.
    """
    window = np.hamming(SUB_FRAME)
    starts = np.linspace(0, PITCH_FRAME - SUB_FRAME, 3).astype(int)
    power = sum(np.abs(np.fft.rfft(frames[:, s:s + SUB_FRAME] * window, NFFT)) ** 2
                for s in starts)
    energy = power.sum(axis=1)
    alive = energy > 1e-9
    if alive.sum() > 20:
        quiet = alive & (energy <= np.percentile(energy[alive], 15))
        # Without real pauses the "quietest" frames are the voice itself: keep them.
        if energy[quiet].mean() < 0.6 * np.percentile(energy[alive], 90):
            power = np.maximum(power - 1.5 * power[quiet].mean(axis=0), 0.02 * power)
    return np.clip(_from_power(power), -1, 1)


def reliability(curve):
    """0..1: height of the best peak above the general level of the curve."""
    return np.clip(curve.max(axis=1) - np.median(curve, axis=1), 0, 1)


def fuse(frames):
    """Fused curve and the weight (0..1) that APS received in every frame."""
    a, c = aps(frames), camdf(frames)
    ra, rc = reliability(a) ** 4, CAMDF_TRUST * reliability(c) ** 4
    weight = (ra / (ra + rc + 1e-9))[:, None]
    return weight * a + (1 - weight) * c, weight[:, 0]


def best_lag(curve):
    """Highest point of each curve, refined between samples."""
    return LAG_MIN + _refine(curve, np.argmax(curve, axis=1))


def _refine(curve, k):
    k = np.clip(k, 1, curve.shape[1] - 2)
    rows = np.arange(len(curve))
    y0, y1, y2 = curve[rows, k - 1], curve[rows, k], curve[rows, k + 1]
    bend = y0 - 2 * y1 + y2
    shift = np.where(np.abs(bend) > 1e-9, 0.5 * (y0 - y2) / np.where(bend == 0, 1, bend), 0)
    return k + np.clip(shift, -0.5, 0.5)


def select_peaks(curve, candidates=6, jump_cost=1.2, octave_cost=0.04):
    """Dynamic programming: strong peaks, no sudden octave jumps."""
    middle = curve[:, 1:-1]
    is_peak = (middle >= curve[:, :-2]) & (middle > curve[:, 2:])
    height = np.where(is_peak, middle, -1.0) - octave_cost * np.log2(LAGS[1:-1] / LAG_MIN)
    order = np.argsort(-height, axis=1)[:, :candidates]
    score = np.take_along_axis(height, order, axis=1)
    pitch = np.log2(LAGS[1:-1][order])
    total, back = score[0].copy(), np.zeros(order.shape, dtype=int)
    for t in range(1, len(curve)):
        moves = total[None, :] - jump_cost * np.abs(pitch[t][:, None] - pitch[t - 1][None, :])
        back[t] = moves.argmax(axis=1)
        total = moves.max(axis=1) + score[t]
    path = np.empty(len(curve), dtype=int)
    path[-1] = total.argmax()
    for t in range(len(curve) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    index = order[np.arange(len(curve)), path] + 1
    return LAG_MIN + _refine(curve, index), curve[np.arange(len(curve)), index]


SINGLE_METHODS = {"ACF": acf, "AMDF": amdf, "CAMDF": camdf, "APS": aps}


def estimate(audio, method="Hybrid"):
    """F0 in Hz for every 10 ms, without deciding voiced/unvoiced."""
    frames = pitch_frames(audio)
    if method == "Hybrid":
        return SAMPLE_RATE / select_peaks(fuse(frames)[0])[0]
    if method == "Fusion only":
        return SAMPLE_RATE / best_lag(fuse(frames)[0])
    return SAMPLE_RATE / best_lag(SINGLE_METHODS[method](frames))


def track(audio, speech_mask):
    """Final pitch line: F0 where the voice has pitch, NaN elsewhere."""
    fused, weight = fuse(pitch_frames(audio))
    lag, confidence = select_peaks(fused)
    f0 = SAMPLE_RATE / lag
    # Autocorrelation peaks shrink with the lag; undo that before judging them.
    window = np.hamming(SUB_FRAME)
    shape = _from_power((np.abs(np.fft.rfft(window, NFFT)) ** 2)[None])[0]
    confidence = np.clip(confidence / np.interp(lag, LAGS, np.maximum(shape, 0.3)), 0, 1)
    n = min(len(f0), len(speech_mask))
    voiced = speech_mask[:n] & (confidence[:n] > VOICING_THRESHOLD)
    return np.where(voiced, f0[:n], np.nan), confidence[:n], weight[:n]
