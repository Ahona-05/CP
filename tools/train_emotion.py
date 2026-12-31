"""Train and honestly test the emotion classifier used by the app.

    python tools/train_emotion.py DATASETS_FOLDER

See tools/emotion_datasets.py for the six datasets and where to put them.
WavLM itself is not changed; only a small classifier on top of it is trained.

Two tests, always on people the classifier has never heard:
  new people    other people of the same datasets are in the training data
  new dataset   the whole dataset (language, microphones, people) is left out
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import emotion_datasets  # noqa: E402
from voice import audio as au  # noqa: E402
from voice import emotion  # noqa: E402
from voice.config import EMOTION_MODEL, RESULTS_DIR  # noqa: E402
from voice.preprocess import detect_speech, keep_speech  # noqa: E402

LAYER = 6              # inner layer of WavLM
STRENGTH = 0.001       # regularisation: smaller = simpler classifier
CALM_PEOPLE = 4        # normal speech of this many OTHER people is the baseline, as in the app
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]


def describe(path):
    import torch
    torch.set_num_threads(1)
    if emotion._head is None:
        emotion._head = {"layer": LAYER}
    sound = au.normalize(au.load(path))
    mask = detect_speech(sound)
    return emotion.describe(keep_speech(sound, mask)) if mask.sum() >= 50 else None     # 0.5 s


def descriptions(clips, cache):
    if cache.exists():
        with np.load(cache) as saved:
            if saved["layer"] == LAYER and list(saved["paths"]) == [str(c.path) for c in clips]:
                return saved["values"].astype(np.float32)
    with Pool(4) as pool:
        found = []
        for i, value in enumerate(pool.imap(describe, [c.path for c in clips], chunksize=8)):
            found.append(np.full(1536, np.nan) if value is None else value)
            if i % 500 == 0:
                print(f"{i} of {len(clips)}", flush=True)
    values = np.array(found, dtype=np.float16)
    np.savez(cache, layer=LAYER, paths=[str(c.path) for c in clips], values=values)
    return values.astype(np.float32)


def subtract_baseline(values, speaker, dataset, truth):
    """Compare every clip with the normal speech of a few other people of its dataset."""
    rng, result = np.random.default_rng(0), values.copy()
    calm = {s: values[(speaker == s) & (truth == "Neutral")].mean(axis=0)
            for s in np.unique(speaker[truth == "Neutral"])}
    for s in np.unique(speaker):
        mine = np.flatnonzero(speaker == s)
        others = [o for o in calm if o != s and o.split("/")[0] == dataset[mine[0]]]
        for group in np.array_split(rng.permutation(mine), max(1, len(mine) // 6)):
            chosen = rng.choice(others, min(CALM_PEOPLE, len(others)), replace=False)
            result[group] -= np.mean([calm[o] for o in chosen], axis=0)
    return result


def train(values, truth, dataset):
    """Logistic regression -> the numbers the app needs."""
    import torch
    weight = np.ones(len(truth))             # every dataset and emotion gets a fair say
    for d in np.unique(dataset):
        for e in EMOTIONS:
            group = (dataset == d) & (truth == e)
            weight[group] = 1 / np.sqrt(max(1, group.sum()))
    mean, scale = values.mean(axis=0), values.std(axis=0) + 1e-6
    sound = torch.from_numpy(((values - mean) / scale).astype(np.float32))
    target = torch.from_numpy(np.searchsorted(EMOTIONS, truth))
    weight = torch.from_numpy((weight / weight.mean()).astype(np.float32))
    weights = torch.zeros(4, values.shape[1], requires_grad=True)
    bias = torch.zeros(4, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=60, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        wrong = torch.nn.functional.cross_entropy(sound @ weights.T + bias, target, reduction="none")
        total = STRENGTH * (wrong * weight).sum() + 0.5 * (weights ** 2).sum()
        total.backward()
        return total
    optimizer.step(loss)
    return {"layer": LAYER, "mean": mean, "scale": scale, "weights": weights.detach().numpy(),
            "bias": bias.detach().numpy(), "names": np.array(EMOTIONS)}


def logits(head, values):
    return (values - head["mean"]) / head["scale"] @ head["weights"].T + head["bias"]


def chances(scores):
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def soften(scores, truth):
    """One number that makes '80% sure' really mean right 80% of the time."""
    column = np.searchsorted(EMOTIONS, truth)
    options = np.geomspace(0.05, 2, 60)
    loss = [-np.log(chances(scores * k)[np.arange(len(truth)), column] + 1e-9).mean() for k in options]
    return float(options[np.argmin(loss)])


def main(place):
    clips = emotion_datasets.read(place)
    values = descriptions(clips, Path(place) / "descriptions.npz")
    usable = np.isfinite(values[:, 0])
    values = values[usable]
    clips = [c for c, ok in zip(clips, usable) if ok]
    dataset, speaker, truth, sentence = (np.array([getattr(c, k) for c in clips])
                                         for k in ("dataset", "speaker", "emotion", "sentence"))
    values = subtract_baseline(values, speaker, dataset, truth)
    names = [n for n in emotion_datasets.READERS if n in dataset]

    people, places = np.zeros((len(truth), 4)), np.zeros((len(truth), 4))
    everyone = np.random.default_rng(0).permutation(np.unique(speaker))
    for i in range(5):
        test = np.isin(speaker, everyone[i::5])
        learn = ~test
        people[test] = logits(train(values[learn], truth[learn], dataset[learn]), values[test])
    for name in names:
        test = dataset == name
        places[test] = logits(train(values[~test], truth[~test], dataset[~test]), values[test])

    # Bangla once more, with sentences that were never heard either
    fresh = np.full(len(truth), "", dtype=truth.dtype)
    if "subesco" in names:
        voices, texts = np.unique(speaker[dataset == "subesco"]), np.unique(sentence[dataset == "subesco"])
        for i in range(5):
            person, text = np.isin(speaker, voices[i::5]), np.isin(sentence, texts[i::5])
            test, learn = person & text, ~person & ~text
            head = train(values[learn], truth[learn], dataset[learn])
            fresh[test] = np.array(EMOTIONS)[logits(head, values[test]).argmax(axis=1)]

    head = train(values, truth, dataset)
    calm_down = soften(places, truth)
    head["weights"] *= calm_down
    head["bias"] *= calm_down
    np.savez(EMOTION_MODEL, **{k: v.astype(np.float32) if getattr(v, "dtype", None) == np.float64 else v
                               for k, v in head.items()})
    report(names, dataset, speaker, truth, people, places, fresh, calm_down)


def report(names, dataset, speaker, truth, people, places, fresh, calm_down):
    answer_people, answer_places = (np.array(EMOTIONS)[s.argmax(axis=1)] for s in (people, places))
    sure = chances(places * calm_down).max(axis=1) >= emotion.SURE
    lines = ["EMOTION RESULTS (Angry, Happy, Neutral, Sad; guessing = 25%)", "",
             f"{len(truth)} recordings of {len(np.unique(speaker))} people. Every test person is new.", "",
             f"{'Dataset':<17}{'People':>7}{'New people':>12}{'New dataset':>13}"]
    for name in names:
        rows = dataset == name
        lines.append(f"{name:<17}{len(np.unique(speaker[rows])):>7}"
                     f"{np.mean(answer_people[rows] == truth[rows]):>12.0%}"
                     f"{np.mean(answer_places[rows] == truth[rows]):>13.0%}")
    average = [np.mean([np.mean(a[dataset == n] == truth[dataset == n]) for n in names])
               for a in (answer_people, answer_places)]
    lines += [f"{'AVERAGE':<24}{average[0]:>12.0%}{average[1]:>13.0%}", ""]
    if (fresh != "").any():
        done = fresh != ""
        lines += [f"Bangla, new people AND new sentences:  {np.mean(fresh[done] == truth[done]):.0%}", ""]
    lines += ["New dataset = other language, room and microphone.",
              "This is the closest to real use of the app.", "",
              f"The app says 'Not clear' when it is less than {emotion.SURE:.0%} sure.",
              f"New dataset, only clear answers: {np.mean(answer_places[sure] == truth[sure]):.0%} right "
              f"({np.mean(sure):.0%} of recordings)", "",
              "All emotions here are acted. Real feelings are", "weaker and harder to hear."]
    text = "\n".join(lines)
    print(text)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "emotion_results.txt").write_text(text, encoding="utf-8")
    share = chart(truth, answer_people)
    rows = [[n, int(len(np.unique(speaker[dataset == n]))),
             *(float(np.mean(a[dataset == n] == truth[dataset == n])) for a in (answer_people, answer_places))]
            for n in names]
    (RESULTS_DIR / "emotion_results.json").write_text(json.dumps({
        "recordings": len(truth), "people": len(np.unique(speaker)), "new_people": average[0],
        "new_dataset": average[1], "datasets": rows, "emotions": EMOTIONS, "table": share.tolist()}),
        encoding="utf-8")


def chart(truth, answer):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    share = np.array([[np.mean(answer[truth == t] == a) for a in EMOTIONS] for t in EMOTIONS])
    figure = Figure(figsize=(7, 5.5), dpi=130, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    axes.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (row, column), value in np.ndenumerate(share):
        axes.text(column, row, f"{value:.0%}", ha="center", va="center", fontsize=14,
                  color="white" if value > 0.5 else "#333333")
    axes.set_xticks(range(4), EMOTIONS)
    axes.set_yticks(range(4), EMOTIONS)
    axes.set_xlabel("System's answer")
    axes.set_ylabel("Real emotion")
    axes.set_title("Emotion of people the system has never heard")
    figure.savefig(RESULTS_DIR / "emotion_confusion.png")
    return share


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
