"""Test speaker identification on an outside dataset (one folder per person).

    python tools/outside_benchmark.py DATASET_FOLDER [threshold]

Half of the people are registered with 3 recordings each and tested with 3
others; the other half are strangers who must be "Unknown". Then the halves
swap. Works with any layout where the first folder level is the person,
for example LibriSpeech or AudioMNIST.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice import audio as au  # noqa: E402
from voice.config import RESULTS_DIR  # noqa: E402
from voice.speakers import DEFAULT_THRESHOLD, centre, voiceprint  # noqa: E402

ENROL, TEST = 3, 3


def prints_of(folder):
    """The first usable recordings of one person."""
    vectors = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in au.AUDIO_TYPES):
        vector = voiceprint(au.load(path))
        if vector is not None:
            vectors.append(vector)
        if len(vectors) == ENROL + TEST:
            break
    return vectors


def main(place, threshold):
    folders = sorted(p for p in Path(place).iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as pool:
        people = [v for v in pool.map(prints_of, folders) if len(v) == ENROL + TEST]
    closest = named = wrong = known = taken = strangers = 0
    for half in (0, 1):
        registered = people[half::2]
        profiles = np.array([centre(v[:ENROL]) for v in registered])
        for i, vectors in enumerate(registered):
            for vector in vectors[ENROL:]:
                scores = profiles @ vector
                right, sure = scores.argmax() == i, scores.max() >= threshold
                known += 1
                closest += right
                named += right and sure
                wrong += (not right) and sure
        for vectors in people[1 - half::2]:
            for vector in vectors:
                strangers += 1
                taken += (profiles @ vector).max() >= threshold
    text = "\n".join([
        "OUTSIDE DATASET TEST", "",
        f"Dataset: {Path(place).name}     People: {len(people)}     Threshold: {threshold:.2f}",
        f"Each round: about {len(people) // 2} registered people and {len(people) // 2} strangers.", "",
        f"Closest voice is the right person:   {closest} of {known} ({closest / known:.1%})",
        f"Right name given:                    {named} of {known} ({named / known:.1%})",
        f"Wrong name given:                    {wrong} of {known} ({wrong / known:.1%})",
        f"Strangers given somebody's name:     {taken} of {strangers} ({taken / strangers:.1%})"])
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "outside_dataset_results.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_THRESHOLD)
