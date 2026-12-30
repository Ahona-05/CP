"""Reads six free emotion datasets into one list: Angry, Happy, Neutral, Sad.

Put the unpacked datasets in one folder with these names:

    subesco         Bangla    https://zenodo.org/records/4526477
    emozionalmente  Italian   https://zenodo.org/records/12616095
    cremad          English   https://github.com/CheyneyComputerScience/CREMA-D  (AudioWAV files)
    ravdess         English   https://zenodo.org/records/1188976  (Audio_Speech_Actors_01-24)
    emodb           German    https://zenodo.org/records/17651657
    albemo          Albanian  https://zenodo.org/records/21638085
"""
import csv
from pathlib import Path
from typing import NamedTuple

NAMES = {"ANGRY": "Angry", "HAPPY": "Happy", "SAD": "Sad", "NEUTRAL": "Neutral",        # SUBESCO
         "ANG": "Angry", "HAP": "Happy", "NEU": "Neutral",                              # CREMA-D
         "anger": "Angry", "joy": "Happy", "sadness": "Sad", "neutrality": "Neutral",   # Emozionalmente
         "happiness": "Happy", "neutral": "Neutral",                                    # EmoDB, AlbEmo
         "05": "Angry", "03": "Happy", "04": "Sad", "01": "Neutral"}                    # RAVDESS


class Clip(NamedTuple):
    dataset: str
    speaker: str
    emotion: str
    sentence: str
    path: Path


def _rows(file):
    with open(file, encoding="utf-8-sig", newline="") as opened:
        return list(csv.DictReader(opened))


def _subesco(folder):
    for path in folder.rglob("*.wav"):             # F_01_OISHI_S_1_ANGRY_1.wav
        part = path.stem.split("_")
        if part[-1] in "135":                      # 3 of the 5 repetitions are enough
            yield part[0] + part[1], part[-2].upper(), part[-3], path


def _cremad(folder):
    for path in folder.rglob("*.wav"):             # 1001_DFA_ANG_XX.wav
        speaker, sentence, emotion, _ = path.stem.split("_")
        yield speaker, emotion, sentence, path


def _ravdess(folder):
    for path in folder.rglob("*.wav"):             # 03-01-05-01-02-01-12.wav
        part = path.stem.split("-")
        yield part[6], part[2], part[4], path


def _emozionalmente(folder):
    for row in _rows(folder / "metadata" / "samples.csv"):
        yield row["actor"], row["emotion_expressed"], row["sentence"], folder / "audio" / row["file_name"]


def _emodb(folder):
    for row in _rows(folder / "db.emotion.csv"):   # wav/03a01Fa.wav
        path = folder / row["file"]
        yield path.stem[:2], row["emotion"], path.stem[2:5], path


def _albemo(folder):
    for row in _rows(folder / "manifest.csv"):
        yield row["speaker"], row["emotion_en"], row["sentence"], folder / row["filename"]


READERS = {"subesco": _subesco, "emozionalmente": _emozionalmente, "cremad": _cremad,
           "ravdess": _ravdess, "emodb": _emodb, "albemo": _albemo}


def read(place):
    clips = [Clip(name, f"{name}/{speaker}", NAMES[emotion], f"{name}/{sentence}", path)
             for name, reader in READERS.items() if (Path(place) / name).is_dir()
             for speaker, emotion, sentence, path in reader(Path(place) / name)
             if emotion in NAMES and path.exists()]
    return sorted(clips, key=lambda clip: str(clip.path))
