"""Compare the pitch methods where the true pitch is known exactly.

Real recordings are re-synthesised with the WORLD vocoder from a chosen pitch
line, so the correct F0 of every frame is known. Noise is then added.

    pip install pyworld "setuptools<80"
    python tools/pitch_benchmark.py FILE_OR_FOLDER [FILE_OR_FOLDER ...]

Error = share of voiced frames whose pitch is more than 10% wrong.
"""
import json
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice import audio as au, pitch  # noqa: E402
from voice.config import HOP, RESULTS_DIR, SAMPLE_RATE  # noqa: E402

METHODS = ["AMDF", "CAMDF", "ACF", "APS", "Fusion only", "pYIN (librosa)", "Hybrid"]
LEVELS = [("clean", None)] + [(n, d) for n in ("white", "pink", "babble") for d in (10, 5, 0)]


def known_pitch_version(path):
    """-> (sound, true F0 per 10 ms, frames that are certainly voiced)"""
    import pyworld as pw
    x = au.normalize(au.load(path)).astype(np.float64)
    options = dict(f0_floor=65, f0_ceil=420, frame_period=10)
    f0, t = pw.harvest(x, SAMPLE_RATE, **options)
    f0 = pw.stonemask(x, f0, t, SAMPLE_RATE)
    second, _ = pw.dio(x, SAMPLE_RATE, **options)
    y = pw.synthesize(f0, pw.cheaptrick(x, f0, t, SAMPLE_RATE),
                      pw.d4c(x, f0, t, SAMPLE_RATE), SAMPLE_RATE, 10)
    loud = np.array([np.mean(y[max(0, i * HOP - 240):i * HOP + 240] ** 2) if i * HOP - 240 < len(y)
                     else 0 for i in range(len(f0))])
    loud = 10 * np.log10(loud + 1e-12)
    agree = np.abs(np.log2(np.maximum(second, 1) / np.maximum(f0, 1))) < 0.1
    sure = (f0 > 0) & (second > 0) & agree & (loud > loud.max() - 25)
    sure = np.convolve(sure, np.ones(5), "same") == 5
    return y.astype(np.float32), f0, sure


def make_noise(kind, size, rng, others):
    if kind == "white":
        return rng.normal(size=size)
    if kind == "pink":
        spectrum = np.fft.rfft(rng.normal(size=size))
        return np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), size)
    chosen = rng.choice(len(others), min(6, len(others)), replace=False)
    return sum(np.resize(au.normalize(au.load(others[i])), size) for i in chosen)


def test_file(job):
    path, seed, others = job
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    sound, truth, sure = known_pitch_version(path)
    rows = []
    for kind, snr in LEVELS:
        x = sound if snr is None else au.add_noise(sound, make_noise(kind, len(sound), rng, others), snr)
        for method in METHODS:
            if method.startswith("pYIN"):
                import librosa
                found = librosa.pyin(x, fmin=60, fmax=450, sr=SAMPLE_RATE, frame_length=1024,
                                     hop_length=HOP, fill_na=None)[0]
            else:
                found = pitch.estimate(x, method)
            n = min(len(found), len(truth))
            use = sure[:n]
            wrong = ~(np.abs(found[:n][use] / truth[:n][use] - 1) <= 0.1)
            rows.append(((kind, snr), method, wrong.sum(), use.sum()))
    return rows


def main(places):
    files = [f for p in map(Path, places) for f in ([p] if p.is_file() else sorted(p.rglob("*.wav")))]
    jobs = [(f, i, [o for o in files if o.parent != f.parent] or files) for i, f in enumerate(files)]
    counts = defaultdict(lambda: np.zeros(2))
    with ProcessPoolExecutor() as pool:
        for rows in pool.map(test_file, jobs):
            for level, method, wrong, total in rows:
                counts[level, method] += (wrong, total)
    error = {k: 100 * v[0] / v[1] for k, v in counts.items()}
    write_table(error, len(files), int(counts[LEVELS[0], "Hybrid"][1]))
    draw_chart(error)


def by_noise_level(error, method):
    return [error[("clean", None), method]] + [
        np.mean([error[(n, d), method] for n in ("white", "pink", "babble")]) for d in (10, 5, 0)]


def write_table(error, files, frames):
    short = [m.split()[0] for m in METHODS]
    lines = ["PITCH METHOD COMPARISON", "",
             f"{files} recordings, {frames} voiced frames with exactly known pitch.",
             "Numbers: % of frames whose pitch is more than 10% wrong (lower is better).", "",
             f"{'Noise':<14}" + "".join(f"{s:>7}" for s in short)]
    for kind, snr in LEVELS:
        name = "none" if snr is None else f"{kind} {snr} dB"
        lines.append(f"{name:<14}" + "".join(f"{error[(kind, snr), m]:>7.1f}" for m in METHODS))
    lines.append(f"{'AVERAGE':<14}" + "".join(
        f"{np.mean([error[k, m] for k in LEVELS]):>7.1f}" for m in METHODS))
    lines += ["", "10 dB = light noise, 5 dB = medium, 0 dB = noise as loud as the voice.",
              "Fusion = our APS + CAMDF fusion without the final peak selection.",
              "Hybrid = the complete proposed method.",
              "The sound is re-synthesised speech, so real speech may differ a little."]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "pitch_results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    (RESULTS_DIR / "pitch_results.json").write_text(json.dumps({
        "levels": ["none" if snr is None else f"{kind} {snr} dB" for kind, snr in LEVELS],
        "wrong": {m.split()[0]: [round(float(error[k, m]), 1) for k in LEVELS] for m in METHODS}}), encoding="utf-8")


def draw_chart(error):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    ink, muted, blue = "#0b0b0b", "#898781", "#2a78d6"
    figure = Figure(figsize=(7, 5.2), dpi=150, layout="constrained", facecolor="#fcfcfb")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(facecolor="#fcfcfb")
    labels = []
    for method in sorted(("AMDF", "CAMDF", "ACF", "APS", "Hybrid"),
                         key=lambda m: by_noise_level(error, m)[-1]):
        ours = method == "Hybrid"
        values = by_noise_level(error, method)
        axes.plot(range(4), values, color=blue if ours else "#b5b3ac", linewidth=2.6 if ours else 1.8,
                  marker="o", markersize=8 if ours else 5, zorder=3 if ours else 2)
        labels.append(max(values[-1], labels[-1] + 1.7 if labels else 0))    # no overlaps
        axes.text(3.12, labels[-1], f"{'Our hybrid' if ours else method}  {values[-1]:.0f}%",
                  va="center", fontsize=11, color=ink if ours else "#52514e",
                  fontweight="bold" if ours else "normal")
    axes.set_xticks(range(4), ["No noise", "Light\n(10 dB)", "Medium\n(5 dB)", "Heavy\n(0 dB)"])
    axes.set_xlim(-0.15, 4.0)
    axes.set_ylim(0, None)
    axes.set_ylabel("Wrong pitch (% of voiced frames)", color="#52514e")
    axes.set_title("The hybrid makes the fewest pitch errors at every noise level",
                   loc="left", fontsize=12, color=ink)
    axes.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(colors=muted, length=0)
    figure.savefig(RESULTS_DIR / "pitch_comparison.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
