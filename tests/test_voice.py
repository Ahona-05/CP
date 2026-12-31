"""Run with:  python -m pytest      (no microphone, model or recordings needed)"""
import numpy as np
import pytest

from voice import analysis, audio, emotion, esp32, evaluate, history, pitch, preprocess, speakers, spectrum

SR = 16000
RNG = np.random.default_rng(0)


def voice(f0, seconds=3.0):
    """Buzz with 25 harmonics and a slow pitch change, like a sung vowel."""
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.03 * np.sin(2 * np.pi * 3 * t))) / SR
    return sum(np.sin(k * phase) / k for k in range(1, 26) if k * f0 < 7000).astype(np.float32) * 0.2


def sentence(f0=200, seconds=3.0):
    room = lambda s: RNG.normal(0, 1e-3, int(s * SR)).astype(np.float32)
    syllables = 0.55 + 0.45 * np.sin(2 * np.pi * 4 * np.arange(int(seconds * SR)) / SR)
    talk = (voice(f0, seconds) * syllables).astype(np.float32)
    return np.concatenate([room(1), talk + room(seconds), room(1)])


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(speakers, "SPEAKERS_DIR", tmp_path / "people")
    monkeypatch.setattr(speakers, "INDEX_FILE", tmp_path / "people" / "speakers.json")
    monkeypatch.setattr(speakers, "DATA_DIR", tmp_path)
    monkeypatch.setattr(speakers, "CACHE_FILE", tmp_path / "cache.npz")
    monkeypatch.setattr(speakers, "CALM_FILE", tmp_path / "calm.npz")
    monkeypatch.setattr(speakers, "UNKNOWN_DIR", tmp_path / "strangers")
    monkeypatch.setattr(speakers, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(history, "DATA_DIR", tmp_path)
    monkeypatch.setattr(history, "HISTORY_DB", tmp_path / "history.db")
    return tmp_path


@pytest.mark.parametrize("f0", [85, 120, 200, 320])
@pytest.mark.parametrize("method", ["ACF", "CAMDF", "APS", "Hybrid"])
def test_pitch_methods_find_a_known_pitch(f0, method):
    found = np.median(pitch.estimate(voice(f0), method)[20:-20])
    assert found == pytest.approx(f0, rel=0.03)


def test_hybrid_survives_noise():
    noisy = audio.add_noise(voice(150), RNG.normal(size=3 * SR), 0)
    found = pitch.estimate(noisy)[20:-20]
    assert np.mean(np.abs(found / 150 - 1) < 0.1) > 0.95


def test_speech_is_separated_from_silence():
    mask = preprocess.detect_speech(sentence())
    assert mask[110:390].mean() > 0.95
    assert mask[:80].mean() < 0.1 and mask[-80:].mean() < 0.1


@pytest.mark.parametrize("sound", [np.zeros(3 * SR), RNG.normal(0, 0.05, 3 * SR), np.zeros(10)])
def test_silence_and_steady_noise_are_not_speech(sound):
    assert preprocess.detect_speech(sound.astype(np.float32)).sum() < 20


def test_wiener_reduces_noise():
    clean = sentence()
    noisy = audio.add_noise(clean, RNG.normal(size=len(clean)), 5)
    error = lambda x: np.mean((x - clean) ** 2)
    assert error(preprocess.wiener(noisy)) < 0.5 * error(noisy)


def test_audio_is_converted_to_mono_16k(tmp_path):
    import soundfile as sf
    sf.write(tmp_path / "x.wav", np.stack([voice(200), voice(200)], 1), 48000)
    assert len(audio.load(tmp_path / "x.wav")) == SR
    (tmp_path / "bad.wav").write_text("not sound")
    with pytest.raises(ValueError):
        audio.load(tmp_path / "bad.wav")


def test_bad_recordings_are_refused(folders):
    with pytest.raises(ValueError, match="quiet"):
        speakers.add_recording("Ahona", sentence() * 0.01)
    with pytest.raises(ValueError, match="Not enough"):
        speakers.add_recording("Ahona", sentence(seconds=1))
    with pytest.raises(ValueError, match="name"):
        speakers.add_recording("  ", sentence())


def test_same_name_uses_the_same_person(folders):
    speakers.add_recording("Ahona", sentence())
    speakers.add_recording(" ahona ", sentence())
    people = speakers.list_people()
    assert len(people) == 1 and len(people[0][2]) == 2


def test_decision_known_unsure_unknown():
    profiles = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
    decide = lambda s: speakers.decide(np.array([s, 0.0]), profiles, 0.55)[:2]
    assert decide(0.8) == ("A", "known")
    assert decide(0.5) == ("Not sure", "unsure")
    assert decide(0.2) == ("Unknown", "unknown")


def test_evaluation_never_tests_a_file_against_itself(tmp_path):
    prints, people = {}, {}
    for i, name in enumerate("ABC"):
        people[name] = [tmp_path / f"{name}{k}.wav" for k in range(4)]
        for path in people[name]:
            vector = np.eye(3)[i] + RNG.normal(0, 0.1, 3)
            prints[path] = vector / np.linalg.norm(vector)
    known, removed, _ = evaluate.make_trials(people, prints, [])
    assert len(known) == len(removed) == 12
    assert all(t.scores[t.truth] < 0.99999 for t in known)
    threshold = evaluate.best_threshold(known, removed)
    assert evaluate.rates(known, removed, threshold) == (1.0, 0.0)


@pytest.fixture
def identifier(monkeypatch):
    """Replaces the neural network: 'voiceprint' depends only on the pitch."""
    def fake(sound):
        f0 = np.median(pitch.estimate(sound))
        return np.array([1.0, 0.0]) if f0 > 165 else np.array([0.0, 1.0])
    monkeypatch.setattr(analysis.encoder, "embed", fake)
    who = speakers.Identifier()
    who.profiles = {"High": np.array([1.0, 0.0]), "Low": np.array([0.0, 1.0])}
    return who


def test_full_analysis(identifier):
    result = analysis.analyze(sentence(220), identifier)
    assert (result.speaker, result.status, result.gender) == ("High", "known", "Female")
    assert result.median_f0 == pytest.approx(220, rel=0.03)
    assert analysis.analyze(np.zeros(3 * SR, np.float32), identifier).status == "silent"


def test_live_listening_separates_two_sentences(identifier):
    stream = np.concatenate([sentence(220, 10), sentence(110, 3), sentence(220, 0.5)])
    listener = analysis.LiveListener(identifier)
    answers = [a for i in range(0, len(stream), 3200) if (a := listener.step(stream[i:i + 3200]))]
    assert [r.speaker for r, finished in answers if finished] == ["High", "Low"]
    assert sum(not finished for _, finished in answers) >= 6      # updates while talking


def test_slow_computer_does_not_mix_two_people(identifier):
    stream = np.concatenate([sentence(220, 3), sentence(110, 3), sentence(220, 0.5)])
    listener, answers = analysis.LiveListener(identifier), []
    for i in range(0, len(stream), 6 * SR):             # sound arrives in 6-second lumps
        answers.append(listener.step(stream[i:i + 6 * SR]))
    answers += [listener.step(np.zeros(0, np.float32)) for _ in range(3)]
    assert [a[0].speaker for a in answers if a and a[1]] == ["High", "Low"]


def test_history(folders, identifier):
    history.add(analysis.analyze(sentence(110), identifier), "test")
    row = history.latest()[0]
    assert row[1] == "Low" and row[4] == "Male" and row[7] == "test"
    history.clear()
    assert history.latest() == []


def test_weak_recording_is_moved_not_destroyed(folders):
    path = speakers.add_recording("Tonni", sentence())
    speakers.set_aside(path)
    assert not path.exists() and speakers.list_people() == []
    assert len(list((folders / "removed_recordings").rglob("*.wav"))) == 1


def test_history_from_the_older_version_still_opens(folders, identifier):
    import sqlite3
    with sqlite3.connect(folders / "history.db") as old:
        old.execute("CREATE TABLE history (id INTEGER PRIMARY KEY, time TEXT, speaker TEXT, score REAL,"
                    " gender TEXT, median_f0 REAL, seconds REAL, source TEXT)")
        old.execute("INSERT INTO history (time, speaker, score) VALUES ('2026-01-01', 'Old', 0.7)")
    old.close()
    history.add(analysis.analyze(sentence(110), identifier), "new")
    assert [row[1] for row in history.latest()] == ["Low", "Old"]


def test_strangers_are_kept_apart_from_registered_people(folders):
    speakers.add_stranger("Guest 1", sentence())
    speakers.add_stranger("Guest 1", sentence())
    assert [(name, len(paths)) for name, paths in speakers.list_strangers()] == [("Guest_1", 2)]
    assert speakers.list_people() == []


def test_emotion_model_gives_four_chances_that_add_up(monkeypatch):
    with np.load(emotion.EMOTION_MODEL) as saved:
        monkeypatch.setattr(emotion, "_head", dict(saved))
    answer, scores = emotion.classify(np.zeros(1536), np.zeros(1536))
    assert sorted(scores) == ["Angry", "Happy", "Neutral", "Sad"]
    assert sum(scores.values()) == pytest.approx(1)
    assert answer == "Neutral"          # exactly like normal speech


def test_emotion_is_part_of_the_analysis(identifier, monkeypatch):
    monkeypatch.setattr(analysis.emotion, "describe", lambda sound: np.zeros(1))
    monkeypatch.setattr(analysis.emotion, "classify", lambda sound, calm: ("Happy", {"Happy": 0.9}))
    assert analysis.analyze(sentence(), identifier).emotion == "-"     # nothing to compare with yet
    identifier.calm = np.zeros(1)
    assert analysis.analyze(sentence(), identifier).emotion == "Happy"


# --- ESP32 ------------------------------------------------------------------

def packet(number, sound):
    data = (sound * 32767).astype("<i2")
    checksum = int(data.astype(int).sum()) & 0xFFFF
    return b"VOX1" + bytes([number % 256]) + checksum.to_bytes(2, "little") + data.tobytes()


def test_esp32_packets_survive_noise_on_the_cable():
    sound = voice(200, 1.6)[:100 * 256]
    packets = [packet(i + 200, sound[i * 256:(i + 1) * 256]) for i in range(100)]
    packets[10] = packets[10][:300] + b"\x00\x55" + packets[10][302:]      # damaged
    del packets[50]                                                        # lost
    stream = b"boot text VOX" + b"".join(packets)
    reader = esp32.PacketReader()
    heard = np.concatenate([reader.feed(stream[i:i + 97]) for i in range(0, len(stream), 97)])
    assert len(heard) == len(sound) and reader.lost == 2                    # the timing stays right
    kept = np.r_[0:10 * 256, 11 * 256:50 * 256, 51 * 256:len(sound)]
    assert np.allclose(heard[kept], sound[kept], atol=1e-4)


@pytest.mark.parametrize("sound, good", [
    (np.zeros(5 * SR), False), (np.full(5 * SR, 0.3), False), (RNG.normal(0, 0.0005, 5 * SR), False),
    (np.sign(RNG.normal(size=5 * SR)), False), (sentence(), True)])
def test_esp32_check_recognises_bad_wires(sound, good):
    assert esp32.judge_sound(np.asarray(sound, np.float32))[0] is good


def test_pulled_cable_is_reported():
    class Cable:
        in_waiting = 0

        def read(self, _):
            raise OSError("gone")
    microphone = esp32.Esp32Microphone()
    microphone.link, microphone.readers, microphone.running = Cable(), [esp32.PacketReader()], True
    microphone.last_sound = float("inf")
    microphone._read()
    with pytest.raises(RuntimeError, match="USB cable"):
        microphone.take()


def test_esp32_recordings_get_their_own_calm_voice(folders, monkeypatch):
    monkeypatch.setattr(speakers.emotion, "ready", lambda: True)
    monkeypatch.setattr(speakers, "voiceprint", lambda sound: np.array([1.0, 0.0], np.float32))
    values = iter(range(1, 9))
    monkeypatch.setattr(speakers, "calm_description", lambda sound: np.array([next(values)], np.float32))
    who = speakers.Identifier()
    for device in ["laptop"] * 4 + ["esp32"] * 4:
        speakers.add_recording("Prity", sentence(), device)
        who.refresh()
    assert who.calm_on("esp32")[0] == 6.5 and who.calm_on("laptop")[0] == 4.5


def test_picture_shows_the_right_frequency():
    tone = np.sin(2 * np.pi * 1000 * np.arange(2 * SR) / SR).astype(np.float32)
    row = spectrum.picture(tone)[40].argmax()
    assert spectrum._CENTRES[row] == pytest.approx(1000, rel=0.05)
    live = spectrum.LivePicture()
    assert sum(len(live.add(tone[i:i + 1000])) for i in range(0, len(tone), 1000)) >= 95


def test_simple_esp32_program_is_understood():
    sound = voice(200, 1.6)[:100 * 256]
    data = (sound * 32767).astype("<i2")
    data[1000] = np.frombuffer(b"\xa5\x5a", "<i2")[0]                 # looks like a start, is sound
    stream = b"\x5a boot \xa5\x5a" + b"".join(b"\xa5\x5a" + data[i:i + 256].tobytes()
                                             for i in range(0, len(data), 256)) + b"\xa5\x5a"
    reader = esp32.SimpleReader()
    heard = np.concatenate([reader.feed(stream[i:i + 97]) for i in range(0, len(stream), 97)])
    assert np.allclose(heard, data / 32768, atol=1e-6)
    assert esp32.PacketReader().feed(stream).size == 0
