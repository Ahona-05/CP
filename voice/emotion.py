"""Emotion from the voice: Angry, Happy, Neutral or Sad.

WavLM (a speech model trained by Microsoft on 94,000 hours of speech) describes
the sound; a small classifier trained by us on six sets of acted emotions
(Bangla, English, Italian, German, Albanian) gives the answer. See
tools/train_emotion.py.

Microphones and rooms change that description more than feelings do. So the
sound is always compared with a baseline: how normal, calm speech sounds on
this computer, learnt from the registered recordings.
"""
import threading

import numpy as np

from .config import EMOTION_MODEL, EMOTION_WEIGHTS

LONGEST = 8 * 16000
SURE = 0.55                 # below this the answer is "Not clear"
_lock = threading.Lock()
_model = None
_head = None


def load(progress=None):
    """Prepare both parts; downloads WavLM (about 378 MB) the first time."""
    global _model, _head
    with _lock:
        if _head is None:
            with np.load(EMOTION_MODEL) as saved:
                _head = dict(saved)
        if _model is None:
            import torch
            from torchaudio.models import wavlm_model
            from torchaudio.pipelines import WAVLM_BASE_PLUS as bundle
            if not EMOTION_WEIGHTS.exists():
                if progress:
                    progress("First start: downloading the emotion model (378 MB). Please wait...")
                EMOTION_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
                part = EMOTION_WEIGHTS.with_suffix(".part")
                torch.hub.download_url_to_file(
                    f"https://download.pytorch.org/torchaudio/models/{bundle._path}", str(part))
                part.replace(EMOTION_WEIGHTS)
            model = wavlm_model(**bundle._params)
            model.load_state_dict(torch.load(EMOTION_WEIGHTS, map_location="cpu", weights_only=True))
            _model = model.eval()


def ready():
    return _model is not None


def describe(speech):
    """1536 numbers: mean and spread over time of one inner layer of WavLM."""
    import torch
    load()
    layer = int(_head["layer"])
    with _lock, torch.no_grad():
        sound = torch.from_numpy(np.array(speech[-LONGEST:], dtype=np.float32))[None]
        hidden = _model.extract_features(sound, num_layers=layer)[0][-1][0]
        return torch.cat([hidden.mean(0), hidden.std(0, correction=0)]).numpy()


def classify(description, baseline):
    """-> (answer, {emotion: probability})"""
    values = (description - baseline - _head["mean"]) / _head["scale"]
    logits = _head["weights"] @ values + _head["bias"]
    chances = np.exp(logits - logits.max())
    chances /= chances.sum()
    scores = {str(name): float(p) for name, p in zip(_head["names"], chances)}
    best = max(scores, key=scores.get)
    return (best if scores[best] >= SURE else "Not clear"), scores
