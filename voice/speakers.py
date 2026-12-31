"""Registered people: their recordings, their voiceprints, and who is speaking."""
import json
import re
from datetime import datetime
from uuid import uuid4

import numpy as np

from . import audio as au
from . import emotion, encoder
from .config import DATA_DIR, INDEX_FILE, MIN_SPEECH_SECONDS, SPEAKERS_DIR, UNKNOWN_DIR
from .preprocess import detect_speech, keep_speech

DEFAULT_THRESHOLD = 0.55   # similarity needed before we say a name
UNSURE_MARGIN = 0.07       # just below the threshold: "not sure", ask to speak again
SETTINGS_FILE = DATA_DIR / "settings.json"
CACHE_FILE = DATA_DIR / "voiceprints.npz"
CALM_FILE = DATA_DIR / "calm_speech.npz"


# --- people and recordings -------------------------------------------------

def read_index():
    if not INDEX_FILE.exists():
        return {}
    return json.loads(INDEX_FILE.read_text(encoding="utf-8"))


def recordings(folder):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in au.AUDIO_TYPES)


def list_people():
    """[(id, display name, [recordings])] sorted by name; folders without an
    index entry are accepted too and use the folder name."""
    index = read_index()
    folders = [p for p in SPEAKERS_DIR.iterdir() if p.is_dir()] if SPEAKERS_DIR.exists() else []
    people = [(p.name, index.get(p.name, {}).get("name", p.name), recordings(p)) for p in folders]
    return sorted((p for p in people if p[2]), key=lambda p: p[1].lower())


def display_name(name):
    return name.title() if name.islower() else name


def add_recording(name, audio, device="laptop"):
    """Save one checked recording for a person (new or existing)."""
    name = " ".join(name.split())
    if not name:
        raise ValueError("Please type the person's name first.")
    problem = check_quality(audio)
    if problem:
        raise ValueError(problem)
    index = read_index()
    person = next((k for k, v in index.items() if v["name"].casefold() == name.casefold()), None)
    if person is None:
        prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")[:24] or "speaker"
        person = f"{prefix}_{uuid4().hex[:8]}"
        index[person] = {"name": name}
        SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_FILE.write_text(json.dumps(index, indent=4, ensure_ascii=False), encoding="utf-8")
    ending = "" if device == "laptop" else f"_{device}"
    path = SPEAKERS_DIR / person / f"sample_{datetime.now():%Y%m%d_%H%M%S_%f}{ending}.wav"
    au.save(path, audio)
    return path


def add_stranger(name, audio):
    """Save a recording that is only used to test the answer "Unknown"."""
    problem = check_quality(audio)
    if problem:
        raise ValueError(problem)
    folder = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "stranger"
    path = UNKNOWN_DIR / folder / f"sample_{datetime.now():%Y%m%d_%H%M%S_%f}.wav"
    au.save(path, audio)
    return path


def list_strangers():
    """[(name, [recordings])]; files lying directly in the folder are one group."""
    if not UNKNOWN_DIR.exists():
        return []
    groups = [(p.name, recordings(p)) for p in sorted(UNKNOWN_DIR.iterdir()) if p.is_dir()]
    groups.append(("Other files", recordings(UNKNOWN_DIR)))
    return [g for g in groups if g[1]]


def set_aside(path):
    """Take a poor recording out of use without destroying it."""
    folder = DATA_DIR / "removed_recordings" / path.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    path.replace(folder / path.name)


def check_quality(audio):
    """Reason to reject a recording, or None when it is good enough."""
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak < 0.02:
        return "Too quiet. Raise the microphone volume or move closer, then try again."
    if np.mean(np.abs(audio) > 0.985) > 0.001:
        return "Too loud, the sound is distorted. Lower the microphone volume and try again."
    if detect_speech(au.normalize(audio)).sum() / 100 < 2.5:
        return "Not enough speech. Keep talking for the whole recording."
    return None


# --- voiceprints -----------------------------------------------------------

def voiceprint(audio):
    """Voiceprint of the speech in a signal, or None if there is too little."""
    audio = au.normalize(audio)
    mask = detect_speech(audio)
    if mask.sum() / 100 < MIN_SPEECH_SECONDS:
        return None
    return encoder.embed(keep_speech(audio, mask))


def calm_description(audio):
    """How the speech in a signal sounds to the emotion model (or None)."""
    audio = au.normalize(audio)
    mask = detect_speech(audio)
    if mask.sum() / 100 < MIN_SPEECH_SECONDS:
        return None
    return emotion.describe(keep_speech(audio, mask))


def _read_cache(file):
    if not file.exists():
        return {}
    try:
        with np.load(file) as saved:
            return dict(saved)
    except Exception:            # half-written file: simply compute again
        return {}


def _from_files(paths, compute, file, progress, message):
    """compute(sound) for every recording; unchanged recordings come from the cache."""
    cache, result, changed = _read_cache(file), {}, False
    for i, path in enumerate(paths):
        stat = path.stat()
        key = f"{path.parent.name}/{path.name}|{stat.st_size}|{stat.st_mtime_ns}"
        if key not in cache:
            if progress:
                progress(f"{message} {i + 1} of {len(paths)}")
            try:
                vector = compute(au.load(path))
            except ValueError:
                vector = None
            cache[key] = np.zeros(0, np.float32) if vector is None else vector
            changed = True
        if cache[key].size:
            result[path] = cache[key]
    if changed:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(file, **cache)
    return result


def voiceprints_of(paths, progress=None):
    return _from_files(paths, voiceprint, CACHE_FILE, progress, "Learning voices...")


def calm_descriptions_of(paths, progress=None):
    return _from_files(paths, calm_description, CALM_FILE, progress, "Learning normal speech...")


def centre(vectors):
    mean = np.mean(vectors, axis=0)
    return mean / (np.linalg.norm(mean) + 1e-10)


# --- the decision ----------------------------------------------------------

def read_threshold():
    try:
        return float(json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))["threshold"])
    except (OSError, ValueError, KeyError):
        return DEFAULT_THRESHOLD


def write_threshold(value):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({"threshold": round(float(value), 3)}), encoding="utf-8")


def decide(vector, profiles, threshold):
    """-> (answer, status, scores). status: known | unsure | unknown."""
    scores = {name: float(vector @ profile) for name, profile in profiles.items()}
    best = max(scores, key=scores.get)
    if scores[best] >= threshold:
        return best, "known", scores
    if scores[best] >= threshold - UNSURE_MARGIN:
        return "Not sure", "unsure", scores
    return "Unknown", "unknown", scores


class Identifier:
    """Holds one averaged voiceprint per registered person."""

    def __init__(self):
        self.profiles = {}
        self.threshold = DEFAULT_THRESHOLD
        self.calm = None           # how normal speech sounds here
        self.calm_esp32 = None     # the same through the ESP32 microphone, which sounds different

    def calm_on(self, device):
        return self.calm_esp32 if device == "esp32" and self.calm_esp32 is not None else self.calm

    def refresh(self, progress=None):
        profiles, calm, calm_esp32 = {}, [], []
        people = list_people()
        files = [p for _, _, paths in people for p in paths]
        known = voiceprints_of(files, progress)
        spoken = calm_descriptions_of(files, progress) if emotion.ready() else {}
        for _, name, paths in people:
            vectors = [known[p] for p in paths if p in known]
            if vectors:
                profiles[display_name(name)] = centre(vectors)
            sounds = [spoken[p] for p in paths if p in spoken]
            if sounds:
                calm.append(np.mean(sounds, axis=0))
            calm_esp32 += [spoken[p] for p in paths if p in spoken and p.stem.endswith("_esp32")]
        self.profiles = profiles
        self.calm = np.mean(calm, axis=0) if calm else None
        self.calm_esp32 = np.mean(calm_esp32, axis=0) if len(calm_esp32) >= 4 else None
        self.threshold = read_threshold()
        return len(profiles)
