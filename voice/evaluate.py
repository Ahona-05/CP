"""Honest measurement of the speaker identification.

Each registered recording is tested against profiles built WITHOUT it.
"Unknown" is tested with data/unknown_speakers; and also by removing a person
completely and checking that the system does not call them someone else.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR, UNKNOWN_DIR
from .audio import AUDIO_TYPES
from .speakers import (DEFAULT_THRESHOLD, centre, display_name, list_people,
                       voiceprints_of, write_threshold)

WEAK_SCORE = 0.55


@dataclass
class Trial:
    truth: str
    path: Path
    scores: dict

    @property
    def best(self):
        return max(self.scores, key=self.scores.get)


def make_trials(people, prints, strangers):
    """people: {name: [paths]}, prints: {path: vector}, strangers: [paths]"""
    people = {n: [p for p in paths if p in prints] for n, paths in people.items()}
    people = {n: paths for n, paths in people.items() if len(paths) >= 2}
    if len(people) < 2:
        raise ValueError("Register at least 2 people with 2 or more recordings each first.")
    full = {n: centre([prints[p] for p in paths]) for n, paths in people.items()}
    known, removed = [], []
    for name, paths in people.items():
        others = {n: v for n, v in full.items() if n != name}
        for path in paths:
            own = centre([prints[p] for p in paths if p != path])
            known.append(Trial(name, path, score(prints[path], {**others, name: own})))
            removed.append(Trial("Unknown", path, score(prints[path], others)))
    outside = [Trial("Unknown", p, score(prints[p], full)) for p in strangers if p in prints]
    return known, removed, outside


def score(vector, profiles):
    return {name: float(vector @ profile) for name, profile in profiles.items()}


def rates(known, unknown, threshold):
    """(share of known answered with the right name, share of unknown given a name)"""
    right = np.mean([t.best == t.truth and t.scores[t.best] >= threshold for t in known])
    wrong = np.mean([t.scores[t.best] >= threshold for t in unknown]) if unknown else 0.0
    return float(right), float(wrong)


def best_threshold(known, unknown):
    options = np.round(np.arange(0.45, 0.681, 0.01), 2)
    cost = [1 - r + w for r, w in (rates(known, unknown, t) for t in options)]
    good = options[np.isclose(cost, min(cost))]
    return float(good[len(good) // 2]) if len(good) else DEFAULT_THRESHOLD


def run(progress=None):
    """Measure, choose the threshold, save the chart and table; returns (text, weak trials)."""
    people = {display_name(name): paths for _, name, paths in list_people()}
    strangers = [p for p in sorted(UNKNOWN_DIR.rglob("*")) if p.suffix.lower() in AUDIO_TYPES] \
        if UNKNOWN_DIR.exists() else []
    prints = voiceprints_of([p for paths in people.values() for p in paths] + strangers, progress)
    known, removed, outside = make_trials(people, prints, strangers)
    threshold = best_threshold(known, outside + removed)
    write_threshold(threshold)
    RESULTS_DIR.mkdir(exist_ok=True)
    names = sorted({t.truth for t in known})
    table = _confusion_chart(known, outside or removed, names, threshold)
    weak = [t for t in known if t.scores[t.truth] < WEAK_SCORE]
    text = _report(known, removed, outside, names, threshold, weak)
    (RESULTS_DIR / "speaker_results.txt").write_text(text, encoding="utf-8")
    right, removed_named = rates(known, removed, threshold)
    data = {"people": names, "recordings": len(known), "threshold": threshold, "right": right,
            "closest": float(np.mean([t.best == t.truth for t in known])),
            "removed_named": removed_named, "strangers": len(outside),
            "strangers_named": rates(known, outside, threshold)[1] if outside else None,
            "weak": [[t.truth, t.path.name, t.scores[t.truth]] for t in weak], "table": table.tolist()}
    (RESULTS_DIR / "speaker_results.json").write_text(json.dumps(data), encoding="utf-8")
    return text, weak


def _report(known, removed, outside, names, threshold, weak):
    closest = sum(t.best == t.truth for t in known)
    right, taken = rates(known, removed, threshold)
    lines = [
        "SPEAKER IDENTIFICATION RESULTS", "",
        f"People: {len(names)}     Recordings tested: {len(known)}",
        f"Threshold chosen from this data: {threshold:.2f}", "",
        f"Closest voice is the right person:     {closest} of {len(known)} ({closest / len(known):.0%})",
        f"Right name given (above threshold):    {round(right * len(known))} of {len(known)} ({right:.0%})",
        "Hard test - person removed, but still",
        f"given somebody else's name:            {round(taken * len(removed))} of {len(removed)} ({taken:.0%})",
    ]
    if outside:
        wrong = rates(known, outside, threshold)[1]
        lines.append(f"Strangers given a registered name:     "
                     f"{round(wrong * len(outside))} of {len(outside)} ({wrong:.0%})")
    else:
        lines += ["", "No recordings of strangers yet: add some in Register > Stranger."]
    lines += ["", "Per person (name     correct     average score):"]
    for name in names:
        mine = [t for t in known if t.truth == name]
        good = sum(t.best == name and t.scores[name] >= threshold for t in mine)
        average = np.mean([t.scores[name] for t in mine])
        lines.append(f"  {name:<16} {good}/{len(mine)}      {average:.2f}")
    if weak:
        lines += ["", "Weak recordings - remove them and record new ones:"]
        lines += [f"  {t.truth}: {t.path.name} (score {t.scores[t.truth]:.2f})" for t in weak]
    lines += ["", "Note: the threshold is chosen on the same recordings it is tested on,",
              "so expect slightly lower numbers with completely new recordings."]
    return "\n".join(lines)


def _confusion_chart(known, unknown, names, threshold):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows, columns = names + ["Unknown"], names + ["Not named"]
    table = np.zeros((len(rows), len(columns)), dtype=int)
    for t in known + unknown:
        answer = t.best if t.scores[t.best] >= threshold else "Not named"
        table[rows.index(t.truth), columns.index(answer)] += 1
    figure = Figure(figsize=(7, 5.5), dpi=130, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    share = table / np.maximum(table.sum(axis=1, keepdims=True), 1)
    axes.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (r, c), value in np.ndenumerate(table):
        axes.text(c, r, value, ha="center", va="center", fontsize=13,
                  color="white" if share[r, c] > 0.5 else "#333333")
    axes.set_xticks(range(len(columns)), columns, rotation=25, ha="right")
    axes.set_yticks(range(len(rows)), rows)
    axes.set_xlabel("System's answer")
    axes.set_ylabel("Who was really speaking")
    axes.set_title("Confusion matrix (number of recordings)")
    figure.savefig(RESULTS_DIR / "confusion_matrix.png")
    return table
