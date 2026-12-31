"""The whole pipeline for one piece of sound: who, pitch, gender, emotion, timing."""
import time
from dataclasses import dataclass, field

import numpy as np

from . import audio as au
from . import emotion, encoder, pitch
from .config import HOP, MIN_SPEECH_SECONDS, SAMPLE_RATE
from .preprocess import detect_speech, energy_and_zcr, estimate_snr, keep_speech, wiener
from .speakers import decide

GENDER_BOUNDARY = 165.0   # Hz, between typical male and female median pitch
WIENER_BELOW_SNR = 15.0   # denoise before pitch only when the room is really noisy


@dataclass
class Result:
    speaker: str = "No speech"
    status: str = "silent"            # known | unsure | unknown | silent
    score: float = 0.0
    scores: dict = field(default_factory=dict)
    gender: str = "-"
    emotion: str = "-"
    emotion_scores: dict = field(default_factory=dict)
    median_f0: float | None = None
    speech_seconds: float = 0.0
    snr: float = 0.0
    seconds_taken: float = 0.0
    start: float = 0.0                # when this sound began, seconds after listening started
    audio: np.ndarray = None
    mask: np.ndarray = None
    f0: np.ndarray = None


def pitch_line(audio):
    """(F0 per 10 ms with NaN where there is no pitch, speech mask, SNR in dB)."""
    mask = detect_speech(audio)
    snr = estimate_snr(audio, mask)
    source = wiener(audio, mask) if snr < WIENER_BELOW_SNR else audio
    return pitch.track(source, mask)[0], mask, snr


def gender_from_pitch(median_f0):
    if median_f0 is None:
        return "-"
    name = "Male" if median_f0 < GENDER_BOUNDARY else "Female"
    return f"{name} (borderline)" if abs(median_f0 - GENDER_BOUNDARY) < 10 else name


def analyze(audio, identifier, device="laptop"):
    start = time.perf_counter()
    audio = au.normalize(audio)
    f0, mask, snr = pitch_line(audio)
    result = Result(audio=audio, mask=mask, f0=f0, snr=snr, speech_seconds=mask.sum() / 100)
    pitched = f0[np.isfinite(f0)]
    # A voice has pitch; a fan, a door or typing does not.
    if result.speech_seconds >= MIN_SPEECH_SECONDS and len(pitched) >= 40:
        result.median_f0 = float(np.median(pitched))
        result.gender = gender_from_pitch(result.median_f0)
        speech = keep_speech(audio, mask)
        if identifier.profiles:
            vector = encoder.embed(speech)
            result.speaker, result.status, result.scores = decide(
                vector, identifier.profiles, identifier.threshold)
            result.score = max(result.scores.values())
        else:
            result.speaker, result.status = "Unknown", "unknown"
        calm = identifier.calm_on(device)
        if calm is not None:                  # emotion needs normal speech to compare with
            result.emotion, result.emotion_scores = emotion.classify(emotion.describe(speech), calm)
    result.seconds_taken = time.perf_counter() - start
    return result


class LiveListener:
    """Follows a running microphone and splits it into sentences.

    step() is called a few times per second. It returns (result, finished) when
    there is something new to show, otherwise None.
    """
    PAUSE = 1.0        # this much silence ends a sentence
    UPDATE = 1.0       # refresh the answer after this much new sound
    PIECE = 3200       # 0.2 s
    LONGEST = 8.0      # only the most recent seconds are analysed

    def __init__(self, identifier, device="laptop"):
        self.identifier = identifier
        self.device = device
        self.heard = 0                                 # samples looked at so far
        self.arrived = np.zeros(0, dtype=np.float32)   # not looked at yet
        self.waiting = np.zeros(0, dtype=np.float32)
        self.since_answer = 0.0

    def step(self, new_audio):
        """Look at the sound in short pieces, so that no pause between two people
        is missed when the computer was busy with the previous answer."""
        self.arrived = np.concatenate([self.arrived, new_audio])
        while len(self.arrived):
            piece, self.arrived = np.split(self.arrived, [min(self.PIECE, len(self.arrived))])
            news = self._step(piece, up_to_date=not len(self.arrived))
            if news:
                return news
        return None

    def _step(self, new_audio, up_to_date):
        self.since_answer += len(new_audio) / SAMPLE_RATE
        self.heard += len(new_audio)
        self.waiting = np.concatenate([self.waiting, new_audio])[-int(self.LONGEST * SAMPLE_RATE):]
        if len(self.waiting) < SAMPLE_RATE:
            return None
        clean = au.to_standard(self.waiting, SAMPLE_RATE)
        mask = detect_speech(clean)
        speech = mask.sum() / 100
        if not mask.any():
            self._restart(keep=1.0)
            return None
        silence = (len(mask) - 1 - np.flatnonzero(mask)[-1]) * HOP / SAMPLE_RATE
        if silence >= self.PAUSE:
            enough = speech >= MIN_SPEECH_SECONDS
            answer = self._answer(clean, True) if enough else None
            self._restart(keep=0.3)
            return answer
        if up_to_date and speech >= MIN_SPEECH_SECONDS and self.since_answer >= self.UPDATE:
            self.since_answer = 0.0
            return self._answer(clean, False)
        return None

    def _answer(self, audio, finished):
        result = analyze(audio, self.identifier, self.device)
        result.start = (self.heard - len(audio)) / SAMPLE_RATE
        return None if result.status == "silent" else (result, finished)

    def _restart(self, keep):
        self.waiting = self.waiting[-int(keep * SAMPLE_RATE):]
